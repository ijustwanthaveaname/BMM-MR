################################################################################
# Mixture Hierarchical Bayesian Model for Mendelian Randomization
# 考虑多效性和零效应的六组分混合模型
################################################################################

library(MASS)
library(mvtnorm)
library(loo)
library(matrixStats)

################################################################################
# 1. 经验贝叶斯先验估计
################################################################################

compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, 
                                     p_X = NULL, annotate_pleiotropic = NULL) {
  
  J <- length(beta_X)
  
  # 计算p值（如果未提供）
  if (is.null(p_X)) {
    p_X <- 2 * pnorm(-abs(beta_X / se_X))
  }
  
  # ========== 1.1 theta和c的统一先验 ==========
  S_liberal <- which(p_X < 1e-3)
  
  if (length(S_liberal) >= 5) {
    gamma_max <- max(abs(beta_Y[S_liberal] / beta_X[S_liberal]), na.rm = TRUE)
    sigma_theta_c_sq <- (gamma_max / 1.96)^2
  } else {
    sigma_theta_c_sq <- 1^2  # 弱信息先验
  }
  
  # ========== 1.2 暴露方差 sigma_x^2 ==========
  S_strong <- which(p_X < 5e-8)
  
  if (length(S_strong) >= 3) {
    beta_X_mean <- mean(beta_X[S_strong])
    se_X_mean_sq <- mean(se_X[S_strong]^2)
    
    sigma_x_sq_hat <- var(beta_X[S_strong]) - se_X_mean_sq
    sigma_x_sq_hat <- max(sigma_x_sq_hat, 1e-6)
    
    a_x <- 3
    b_x <- 2 * sigma_x_sq_hat
  } else {
    a_x <- 2
    b_x <- 0.1
    sigma_x_sq_hat <- b_x / (a_x - 1)
  }
  
  # ========== 1.3 不相关多效性方差 sigma_y^2 (MR-Egger) ==========
  if (length(S_strong) >= 3) {
    weights <- 1 / se_Y[S_strong]^2
    
    # 加权最小二乘（MR-Egger回归）
    X_mat <- cbind(1, beta_X[S_strong])
    W <- diag(weights)
    
    tryCatch({
      coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[S_strong]
      
      residuals <- beta_Y[S_strong] - X_mat %*% coef_egger
      mse <- sum(weights * residuals^2) / (length(S_strong) - 2)
      
      var_coef <- mse * solve(t(X_mat) %*% W %*% X_mat)
      se_intercept <- sqrt(var_coef[1, 1])
      
      alpha_0 <- coef_egger[1]
      z_intercept <- abs(alpha_0 / se_intercept)
      
      if (z_intercept >= 1.96) {
        sigma_y_hat <- se_intercept * sqrt(sum(weights * beta_X[S_strong]^2))
        a_y <- 2.5
        b_y <- 1.5 * sigma_y_hat^2
      } else {
        a_y <- 2
        b_y <- 0.1
        sigma_y_hat <- sqrt(b_y / (a_y - 1))
      }
    }, error = function(e) {
      a_y <<- 2
      b_y <<- 0.1
      sigma_y_hat <<- sqrt(b_y / (a_y - 1))
    })
  } else {
    a_y <- 2
    b_y <- 0.1
    sigma_y_hat <- sqrt(b_y / (a_y - 1))
  }
  
  # ========== 1.4 混合权重的Dirichlet先验 ==========
  if (!is.null(annotate_pleiotropic)) {
    n1 <- sum(annotate_pleiotropic)
    alpha_1 <- c(3, 3, 3, 3, 0.5, 0.5)
    alpha_0 <- c(5, 1, 1, 1, 0.5, 0.5)
    alpha_star <- (n1/J) * alpha_1 + ((J-n1)/J) * alpha_0
  } else {
    alpha_star <- c(5, 1, 1, 1, 0.5, 0.5)
  }
  
  return(list(
    sigma_theta_c_sq = sigma_theta_c_sq,
    a_x = a_x, b_x = b_x, sigma_x_sq_hat = sigma_x_sq_hat,
    a_y = a_y, b_y = b_y, sigma_y_sq_hat = sigma_y_hat,
    alpha_star = alpha_star
  ))
}

################################################################################
# 2. 六组分协方差矩阵
################################################################################

compute_V_matrices <- function(theta, c, sigma_x_sq, sigma_y_sq, epsilon = 1e-4) {
  
  V_list <- list()
  
  # Component 1: Valid IV
  V_list[[1]] <- matrix(c(
    sigma_x_sq, theta * sigma_x_sq,
    theta * sigma_x_sq, theta^2 * sigma_x_sq
  ), 2, 2)
  
  # Component 2: Valid IV + UHP
  V_list[[2]] <- matrix(c(
    sigma_x_sq, theta * sigma_x_sq,
    theta * sigma_x_sq, theta^2 * sigma_x_sq + sigma_y_sq
  ), 2, 2)
  
  # Component 3: Valid IV + CHP
  V_list[[3]] <- matrix(c(
    sigma_x_sq, (theta + c) * sigma_x_sq,
    (theta + c) * sigma_x_sq, (theta + c)^2 * sigma_x_sq
  ), 2, 2)
  
  # Component 4: Valid IV + UHP + CHP
  V_list[[4]] <- matrix(c(
    sigma_x_sq, (theta + c) * sigma_x_sq,
    (theta + c) * sigma_x_sq, (theta + c)^2 * sigma_x_sq + sigma_y_sq
  ), 2, 2)
  
  # Component 5: Direct outcome effect only
  V_list[[5]] <- matrix(c(
    epsilon, 0,
    0, sigma_y_sq
  ), 2, 2)
  
  # Component 6: Null effect
  V_list[[6]] <- matrix(c(
    epsilon, 0,
    0, epsilon
  ), 2, 2)
  
  return(V_list)
}

################################################################################
# 3. 对数似然计算
################################################################################

compute_log_likelihood <- function(beta_hat, Sigma_obs, pi_vec, V_list) {
  
  J <- nrow(beta_hat)
  K <- 6
  
  log_lik_mat <- matrix(0, J, K)
  
  for (j in 1:J) {
    beta_j <- beta_hat[j, ]
    Sigma_j <- Sigma_obs[[j]]
    
    for (k in 1:K) {
      Sigma_total <- V_list[[k]] + Sigma_j
      
      # 确保正定性
      eig <- eigen(Sigma_total, symmetric = TRUE)
      if (any(eig$values < 1e-10)) {
        Sigma_total <- Sigma_total + diag(1e-8, 2)
      }
      
      log_lik_mat[j, k] <- dmvnorm(beta_j, mean = c(0, 0), sigma = Sigma_total, log = TRUE)
    }
  }
  
  # 计算混合对数似然
  log_lik_vec <- numeric(J)
  for (j in 1:J) {
    log_lik_vec[j] <- logSumExp(log(pi_vec) + log_lik_mat[j, ])
  }
  
  total_log_lik <- sum(log_lik_vec)
  
  return(list(
    total = total_log_lik,
    by_snp = log_lik_vec,
    component_mat = log_lik_mat
  ))
}

################################################################################
# 4. 变分推断 (CAVI算法)
################################################################################

variational_inference <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0,
                                  priors, max_iter = 500, tol = 1e-4,
                                  model_config = list(
                                    theta_free = TRUE,
                                    c_free = TRUE,
                                    components = 1:6
                                  )) {
  
  J <- length(beta_X)
  beta_hat <- cbind(beta_X, beta_Y)
  
  # 构建观测协方差矩阵
  Sigma_obs <- lapply(1:J, function(j) {
    matrix(c(
      se_X[j]^2, rho_e * se_X[j] * se_Y[j],
      rho_e * se_X[j] * se_Y[j], se_Y[j]^2
    ), 2, 2)
  })
  
  # 初始化变分参数
  q_theta_mean <- if (model_config$theta_free) 0 else 0
  q_theta_var <- priors$sigma_theta_c_sq
  
  q_c_mean <- if (model_config$c_free) 0 else 0
  q_c_var <- priors$sigma_theta_c_sq
  
  q_sigma_x_sq_a <- priors$a_x + J/2
  q_sigma_x_sq_b <- priors$b_x
  
  q_sigma_y_sq_a <- priors$a_y + J/2
  q_sigma_y_sq_b <- priors$b_y
  
  q_pi_alpha <- priors$alpha_star
  
  # 责任矩阵
  gamma <- matrix(1/6, J, 6)
  
  # ELBO历史
  elbo_history <- numeric(max_iter)
  
  for (iter in 1:max_iter) {
    
    # ========== E-step: 更新责任矩阵 ==========
    
    # 当前参数期望值
    E_theta <- q_theta_mean
    E_c <- q_c_mean
    E_sigma_x_sq <- q_sigma_x_sq_b / (q_sigma_x_sq_a - 1)
    E_sigma_y_sq <- q_sigma_y_sq_b / (q_sigma_y_sq_a - 1)
    E_pi <- q_pi_alpha / sum(q_pi_alpha)
    
    if (!model_config$theta_free) E_theta <- 0
    if (!model_config$c_free) E_c <- 0
    
    # 计算V矩阵
    V_list <- compute_V_matrices(E_theta, E_c, E_sigma_x_sq, E_sigma_y_sq)
    
    # 更新gamma
    for (j in 1:J) {
      log_rho <- numeric(6)
      for (k in 1:6) {
        if (k %in% model_config$components) {
          Sigma_total <- V_list[[k]] + Sigma_obs[[j]]
          log_rho[k] <- digamma(q_pi_alpha[k]) - digamma(sum(q_pi_alpha)) +
            dmvnorm(beta_hat[j, ], mean = c(0, 0), sigma = Sigma_total, log = TRUE)
        } else {
          log_rho[k] <- -Inf
        }
      }
      log_rho <- log_rho - max(log_rho)
      gamma[j, ] <- exp(log_rho) / sum(exp(log_rho))
    }
    
    # ========== M-step: 更新变分参数 ==========
    
    # 更新theta（如果自由估计）
    if (model_config$theta_free) {
      # 简化更新：使用组分1的信息
      N_k1 <- sum(gamma[, 1])
      if (N_k1 > 1) {
        weighted_ratio <- sum(gamma[, 1] * beta_Y / (beta_X + 1e-8)) / N_k1
        q_theta_var <- 1 / (1/priors$sigma_theta_c_sq + N_k1 * E_sigma_x_sq)
        q_theta_mean <- q_theta_var * weighted_ratio * E_sigma_x_sq
      }
    }
    
    # 更新c（如果自由估计）
    if (model_config$c_free) {
      N_k3 <- sum(gamma[, 3])
      if (N_k3 > 1) {
        weighted_ratio <- sum(gamma[, 3] * (beta_Y - E_theta * beta_X) / (beta_X + 1e-8)) / N_k3
        q_c_var <- 1 / (1/priors$sigma_theta_c_sq + N_k3 * E_sigma_x_sq)
        q_c_mean <- q_c_var * weighted_ratio * E_sigma_x_sq
      }
    }
    
    # 更新sigma_x^2
    sum_sq_x <- 0
    for (j in 1:J) {
      for (k in c(1, 2, 3, 4)) {
        if (k %in% model_config$components) {
          sum_sq_x <- sum_sq_x + gamma[j, k] * beta_X[j]^2
        }
      }
    }
    q_sigma_x_sq_b <- priors$b_x + 0.5 * sum_sq_x
    
    # 更新sigma_y^2
    sum_sq_y <- 0
    for (j in 1:J) {
      resid_y <- beta_Y[j] - E_theta * beta_X[j]
      for (k in c(2, 4, 5)) {
        if (k %in% model_config$components) {
          sum_sq_y <- sum_sq_y + gamma[j, k] * resid_y^2
        }
      }
    }
    q_sigma_y_sq_b <- priors$b_y + 0.5 * sum_sq_y
    
    # 更新pi
    q_pi_alpha <- priors$alpha_star + colSums(gamma)
    
    # ========== 计算ELBO ==========
    
    E_log_lik <- sum(gamma * compute_log_likelihood(beta_hat, Sigma_obs, E_pi, V_list)$component_mat)
    
    E_log_prior <- 0
    E_log_prior <- E_log_prior + dnorm(E_theta, 0, sqrt(priors$sigma_theta_c_sq), log = TRUE)
    E_log_prior <- E_log_prior + dnorm(E_c, 0, sqrt(priors$sigma_theta_c_sq), log = TRUE)
    
    entropy <- 0
    entropy <- entropy + 0.5 * log(2 * pi * exp(1) * q_theta_var)
    entropy <- entropy + 0.5 * log(2 * pi * exp(1) * q_c_var)
    entropy <- entropy - sum(gamma * log(gamma + 1e-10))
    
    elbo_history[iter] <- E_log_lik + E_log_prior + entropy
    
    # 收敛检查
    if (iter > 1 && abs(elbo_history[iter] - elbo_history[iter-1]) < tol) {
      cat("变分推断收敛于迭代", iter, "\n")
      break
    }
  }
  
  # 返回后验估计
  return(list(
    theta_mean = q_theta_mean,
    theta_sd = sqrt(q_theta_var),
    c_mean = q_c_mean,
    c_sd = sqrt(q_c_var),
    sigma_x_sq_mean = q_sigma_x_sq_b / (q_sigma_x_sq_a - 1),
    sigma_y_sq_mean = q_sigma_y_sq_b / (q_sigma_y_sq_a - 1),
    pi_mean = q_pi_alpha / sum(q_pi_alpha),
    gamma = gamma,
    elbo = elbo_history[1:iter],
    converged = (iter < max_iter)
  ))
}

################################################################################
# 5. LOO-CV计算（用于模型比较）
################################################################################
################################################################################
# 5. 正确的PSIS-LOO计算（按照Vehtari et al. 2017的方法）
################################################################################

compute_loo_elpd_correct <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0,
                                    posterior_params, model_config) {
  
  J <- length(beta_X)
  beta_hat <- cbind(beta_X, beta_Y)
  
  # 构建观测协方差矩阵
  Sigma_obs <- lapply(1:J, function(j) {
    matrix(c(
      se_X[j]^2, rho_e * se_X[j] * se_Y[j],
      rho_e * se_X[j] * se_Y[j], se_Y[j]^2
    ), 2, 2)
  })
  
  # 使用后验均值计算似然矩阵
  V_list <- compute_V_matrices(
    posterior_params$theta_mean,
    posterior_params$c_mean,
    posterior_params$sigma_x_sq_mean,
    posterior_params$sigma_y_sq_mean
  )
  
  # 创建S x J的对数似然矩阵
  # 这里我们使用后验参数生成"伪后验样本"
  # 在实际应用中，应该使用真实的MCMC后验样本
  S <- 1000  # 伪样本数量
  log_lik_matrix <- matrix(0, S, J)
  
  for (s in 1:S) {
    # 从变分后验中抽取参数样本
    theta_s <- rnorm(1, posterior_params$theta_mean, posterior_params$theta_sd)
    c_s <- rnorm(1, posterior_params$c_mean, posterior_params$c_sd)
    
    # 对于每个SNP，计算在所有组分下的对数似然
    for (j in 1:J) {
      log_lik_j <- numeric(6)
      for (k in 1:6) {
        if (k %in% model_config$components) {
          # 计算总协方差矩阵
          V_k <- compute_V_matrices(theta_s, c_s, 
                                   posterior_params$sigma_x_sq_mean,
                                   posterior_params$sigma_y_sq_mean)[[k]]
          Sigma_total <- V_k + Sigma_obs[[j]]
          
          # 确保正定性
          eig <- eigen(Sigma_total, symmetric = TRUE)
          if (any(eig$values < 1e-10)) {
            Sigma_total <- Sigma_total + diag(1e-8, 2)
          }
          
          log_lik_j[k] <- dmvnorm(beta_hat[j, ], mean = c(0, 0), 
                                 sigma = Sigma_total, log = TRUE)
        } else {
          log_lik_j[k] <- -Inf
        }
      }
      
      # 使用混合权重计算加权对数似然
      # 这里使用logSumExp来数值稳定地计算混合对数似然
      log_lik_matrix[s, j] <- logSumExp(log(posterior_params$pi_mean) + log_lik_j)
    }
  }
  
  # 使用loo包进行PSIS-LOO计算
  tryCatch({
    loo_result <- loo(log_lik_matrix)
    
    # 检查Pareto k诊断
    bad_k <- sum(loo_result$diagnostics$pareto_k > 0.7)
    if (bad_k > 0) {
      warning(sprintf("有 %d 个数据点的Pareto k > 0.7，PSIS-LOO可能不可靠", bad_k))
      
      # 对于有问题的点，我们可以使用K折交叉验证
      if (bad_k > J * 0.2) {  # 如果超过20%的点有问题
        warning("太多数据点的Pareto k值过高，建议使用K折交叉验证")
      }
    }
    
    return(loo_result)
    
  }, error = function(e) {
    warning(paste("PSIS-LOO计算失败:", e$message))
    
    # 后备方案：使用简单的点wise对数似然
    pointwise_elpd <- colMeans(log_lik_matrix)
    elpd_est <- sum(pointwise_elpd)
    se_est <- sqrt(J) * sd(pointwise_elpd)
    
    # 创建类似loo对象的结构
    simple_result <- list(
      estimates = matrix(c(elpd_est, se_est), 1, 2,
                        dimnames = list("elpd_loo", c("Estimate", "SE"))),
      pointwise = data.frame(elpd_loo = pointwise_elpd),
      diagnostics = list(pareto_k = rep(0, J))
    )
    
    return(simple_result)
  })
}

################################################################################
# 6. 改进的模型比较函数（按照论文方法）
################################################################################

compare_models_psisloo <- function(loo_list, model_names) {
  
  n_models <- length(loo_list)
  
  # 提取ELPD估计值
  elpd_estimates <- sapply(loo_list, function(x) {
    if ("estimates" %in% names(x)) {
      x$estimates["elpd_loo", "Estimate"]
    } else {
      NA
    }
  })
  
  # 提取标准误
  elpd_se <- sapply(loo_list, function(x) {
    if ("estimates" %in% names(x)) {
      x$estimates["elpd_loo", "SE"]
    } else {
      NA
    }
  })
  
  # 创建比较矩阵
  comparisons <- matrix(NA, n_models, n_models)
  se_matrix <- matrix(NA, n_models, n_models)
  
  for (i in 1:(n_models-1)) {
    for (j in (i+1):n_models) {
      if (!is.na(elpd_estimates[i]) && !is.na(elpd_estimates[j]) &&
          !is.na(elpd_se[i]) && !is.na(elpd_se[j])) {
        
        # 计算ELPD差异
        elpd_diff <- elpd_estimates[i] - elpd_estimates[j]
        
        # 计算标准误（使用点wise差异的标准误）
        if ("pointwise" %in% names(loo_list[[i]]) && 
            "pointwise" %in% names(loo_list[[j]])) {
          
          pointwise_diff <- loo_list[[i]]$pointwise$elpd_loo - 
            loo_list[[j]]$pointwise$elpd_loo
          se_diff <- sqrt(length(pointwise_diff)) * sd(pointwise_diff, na.rm = TRUE)
        } else {
          # 后备方法
          se_diff <- sqrt(elpd_se[i]^2 + elpd_se[j]^2)
        }
        
        comparisons[i, j] <- elpd_diff
        se_matrix[i, j] <- se_diff
        comparisons[j, i] <- -elpd_diff
        se_matrix[j, i] <- se_diff
      }
    }
  }
  
  # 计算每个模型的胜场数
  win_counts <- numeric(n_models)
  for (i in 1:n_models) {
    for (j in 1:n_models) {
      if (i != j && !is.na(comparisons[i, j]) && !is.na(se_matrix[i, j])) {
        z_score <- comparisons[i, j] / se_matrix[i, j]
        if (z_score > 1.96) {  # 使用更严格的阈值
          win_counts[i] <- win_counts[i] + 1
        }
      }
    }
  }
  
  return(list(
    elpd_estimates = setNames(elpd_estimates, model_names),
    elpd_se = setNames(elpd_se, model_names),
    comparisons = comparisons,
    se_matrix = se_matrix,
    win_counts = setNames(win_counts, model_names),
    best_model = model_names[which.max(win_counts)]
  ))
}

################################################################################
# 7. 改进的主函数（使用正确的PSIS-LOO）
################################################################################

run_mr_mixture_analysis_correct <- function(beta_X, beta_Y, se_X, se_Y, 
                                           rho_e = 0, p_X = NULL,
                                           annotate_pleiotropic = NULL) {
  
  cat("==================================================\n")
  cat("混合层次贝叶斯孟德尔随机化分析 (PSIS-LOO版本)\n")
  cat("==================================================\n\n")
  
  # Step 1: 计算经验贝叶斯先验
  cat("步骤1: 计算经验贝叶斯先验...\n")
  priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X, annotate_pleiotropic)
  
  # Step 2: 定义模型配置
  models <- list(
    # Shared models
    Ms1 = list(theta_free = FALSE, c_free = FALSE, components = c(5, 6)),
    Ms2 = list(theta_free = FALSE, c_free = FALSE, components = c(2, 5, 6)),
    Ms3 = list(theta_free = FALSE, c_free = TRUE, components = c(3, 5, 6)),
    Ms4 = list(theta_free = FALSE, c_free = TRUE, components = c(2, 3, 4, 5, 6)),
    
    # Causal models
    Mc1 = list(theta_free = TRUE, c_free = FALSE, components = c(1, 5, 6)),
    Mc2 = list(theta_free = TRUE, c_free = FALSE, components = c(1, 2, 5, 6)),
    Mc3 = list(theta_free = TRUE, c_free = TRUE, components = c(1, 3, 5, 6)),
    Mc4 = list(theta_free = TRUE, c_free = TRUE, components = c(1, 2, 3, 4, 5, 6))
  )
  
  # Step 3: 拟合所有模型
  cat("步骤2: 拟合8个候选模型...\n")
  results <- list()
  loo_results <- list()
  
  for (model_name in names(models)) {
    cat(sprintf("  拟合模型 %s...\n", model_name))
    
    result <- variational_inference(
      beta_X, beta_Y, se_X, se_Y, rho_e,
      priors, max_iter = 500, tol = 1e-4,
      model_config = models[[model_name]]
    )
    
    results[[model_name]] <- result
    
    # 使用正确的PSIS-LOO计算
    loo_results[[model_name]] <- compute_loo_elpd_correct(
      beta_X, beta_Y, se_X, se_Y, rho_e,
      result, models[[model_name]]
    )
  }
  
  cat("\n步骤3: 模型比较...\n")
  
  # Step 4: Stage I - 因果效应检验
  shared_models <- c("Ms1", "Ms2", "Ms3", "Ms4")
  causal_models <- c("Mc1", "Mc2", "Mc3", "Mc4")
  
  # 使用PSIS-LOO进行比较
  loo_shared <- loo_results[shared_models]
  loo_causal <- loo_results[causal_models]
  
  # 比较最佳共享模型和最佳因果模型
  best_shared <- shared_models[which.max(sapply(loo_shared, function(x) 
    x$estimates["elpd_loo", "Estimate"]))]
  best_causal <- causal_models[which.max(sapply(loo_causal, function(x) 
    x$estimates["elpd_loo", "Estimate"]))]
  
  # 计算ΔELPD和标准误
  elpd_shared_best <- loo_results[[best_shared]]$estimates["elpd_loo", "Estimate"]
  elpd_causal_best <- loo_results[[best_causal]]$estimates["elpd_loo", "Estimate"]
  
  delta_elpd <- elpd_causal_best - elpd_shared_best
  
  # 计算标准误（使用点wise差异）
  pointwise_shared <- loo_results[[best_shared]]$pointwise$elpd_loo
  pointwise_causal <- loo_results[[best_causal]]$pointwise$elpd_loo
  
  if (length(pointwise_shared) == length(pointwise_causal)) {
    pointwise_diff <- pointwise_causal - pointwise_shared
    se_delta <- sqrt(length(pointwise_diff)) * sd(pointwise_diff, na.rm = TRUE)
  } else {
    # 后备方法
    se_shared <- loo_results[[best_shared]]$estimates["elpd_loo", "SE"]
    se_causal <- loo_results[[best_causal]]$estimates["elpd_loo", "SE"]
    se_delta <- sqrt(se_shared^2 + se_causal^2)
  }
  
  z_score <- delta_elpd / se_delta
  p_value <- pnorm(z_score, lower.tail = FALSE)
  
  cat("\n==================================================\n")
  cat("阶段I: 因果效应检验 (PSIS-LOO)\n")
  cat("==================================================\n")
  cat(sprintf("最佳共享模型: %s (ELPD = %.2f)\n", best_shared, elpd_shared_best))
  cat(sprintf("最佳因果模型: %s (ELPD = %.2f)\n", best_causal, elpd_causal_best))
  cat(sprintf("ΔELPD = %.4f (SE = %.4f)\n", delta_elpd, se_delta))
  cat(sprintf("Z = %.4f, P = %.4e\n", z_score, p_value))
  
  # Step 5: Stage II - 因果模型选择
  cat("\n==================================================\n")
  cat("阶段II: 因果模型选择\n")
  cat("==================================================\n")
  
  model_comparison <- compare_models_psisloo(loo_causal, causal_models)
  
  cat(sprintf("最优因果模型: %s\n", model_comparison$best_model))
  cat("各模型胜场数:\n")
  for (m in causal_models) {
    cat(sprintf("  %s: %d\n", m, model_comparison$win_counts[m]))
  }
  
  # 返回结果
  return(list(
    priors = priors,
    models = models,
    results = results,
    loo_results = loo_results,
    model_comparison = model_comparison,
    causal_test = list(
      delta_elpd = delta_elpd,
      se_delta = se_delta,
      z_score = z_score,
      p_value = p_value,
      best_shared = best_shared,
      best_causal = best_causal
    )
  ))
}
################################################################################
# 7. 辅助函数
################################################################################

# 稳定的log-sum-exp
logSumExp <- function(x) {
  max_x <- max(x)
  max_x + log(sum(exp(x - max_x)))
}

# 绘制诊断图
plot_diagnostics <- function(mr_result) {
  
  par(mfrow = c(2, 2))
  
  # 1. ELBO收敛图
  best_model <- mr_result$recommendation$best_model
  elbo <- mr_result$results[[best_model]]$elbo
  plot(elbo, type = "l", lwd = 2, col = "blue",
       main = sprintf("ELBO收敛图 (%s)", best_model),
       xlab = "迭代次数", ylab = "ELBO")
  grid()
  
  # 2. 组分分配
  gamma <- mr_result$results[[best_model]]$gamma
  component_probs <- colMeans(gamma)
  barplot(component_probs, names.arg = paste0("K", 1:6),
          main = "平均组分概率",
          ylab = "概率", col = rainbow(6), ylim = c(0, 1))
  grid()
  
  # 3. ELPD比较
  elpd_vals <- sapply(names(mr_result$loo_results), function(m) {
    est <- mr_result$loo_results[[m]]$estimates["elpd_loo", "Estimate"]
    if (is.na(est) || !is.finite(est)) return(NA)
    return(est)
  })
  se_vals <- sapply(names(mr_result$loo_results), function(m) {
    se <- mr_result$loo_results[[m]]$estimates["elpd_loo", "SE"]
    if (is.na(se) || !is.finite(se)) {
      pw <- mr_result$loo_results[[m]]$pointwise
      if (is.data.frame(pw)) {
        se <- sqrt(length(pw$elpd_loo)) * sd(pw$elpd_loo, na.rm = TRUE)
      } else if (is.list(pw)) {
        se <- sqrt(length(pw$elpd_loo)) * sd(pw$elpd_loo, na.rm = TRUE)
      } else {
        se <- NA
      }
    }
    return(se)
  })
  
  # 只绘制有效值
  valid_idx <- !is.na(elpd_vals) & is.finite(elpd_vals)
  if (sum(valid_idx) > 0) {
    elpd_valid <- elpd_vals[valid_idx]
    se_valid <- se_vals[valid_idx]
    names_valid <- names(mr_result$loo_results)[valid_idx]
    n_valid <- length(elpd_valid)
    
    shared_colors <- ifelse(grepl("^Ms", names_valid), "red", "blue")
    
    plot(1:n_valid, elpd_valid, pch = 19, cex = 1.5,
         col = shared_colors,
         main = "模型ELPD比较",
         xlab = "模型", ylab = "ELPD",
         xaxt = "n", 
         ylim = range(c(elpd_valid - 1.96*se_valid, elpd_valid + 1.96*se_valid), na.rm = TRUE))
    axis(1, at = 1:n_valid, labels = names_valid, las = 2, cex.axis = 0.8)
    arrows(1:n_valid, elpd_valid - 1.96*se_valid, 
           1:n_valid, elpd_valid + 1.96*se_valid,
           angle = 90, code = 3, length = 0.05)
    legend("bottomright", c("Shared", "Causal"), 
           col = c("red", "blue"), pch = 19, cex = 0.8)
    grid()
  } else {
    plot.new()
    text(0.5, 0.5, "无有效ELPD值可绘制", cex = 1.5)
  }
  
  # 4. θ估计比较
  causal_models <- c("Mc1", "Mc2", "Mc3", "Mc4")
  theta_ests <- mr_result$stage2$theta_estimates
  theta_sds <- mr_result$stage2$theta_sds
  
  plot(1:4, theta_ests, pch = 19, cex = 1.5, col = "darkgreen",
       main = "因果效应估计 (θ)",
       xlab = "因果模型", ylab = "θ",
       xaxt = "n", 
       ylim = range(theta_ests - 1.96*theta_sds, theta_ests + 1.96*theta_sds))
  axis(1, at = 1:4, labels = causal_models, cex.axis = 0.9)
  arrows(1:4, theta_ests - 1.96*theta_sds,
         1:4, theta_ests + 1.96*theta_sds,
         angle = 90, code = 3, length = 0.05, col = "darkgreen", lwd = 2)
  abline(h = 0, lty = 2, col = "gray50")
  abline(h = mr_result$recommendation$theta_avg, lty = 2, col = "purple", lwd = 2)
  legend("topright", c("各模型估计", "模型平均"), 
         col = c("darkgreen", "purple"), lty = c(1, 2), lwd = 2, cex = 0.8)
  grid()
  
  par(mfrow = c(1, 1))
}

# 生成详细报告
generate_report <- function(mr_result) {
  
  cat("\n\n")
  cat("################################################################\n")
  cat("#                                                              #\n")
  cat("#        混合层次贝叶斯MR分析 - 详细报告                       #\n")
  cat("#                                                              #\n")
  cat("################################################################\n\n")
  
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("1. 经验贝叶斯先验\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  priors <- mr_result$priors
  cat(sprintf("  σ²(θ,c)  : %.6f\n", priors$sigma_theta_c_sq))
  cat(sprintf("  σ²_x     : InvGamma(%.2f, %.6f), 期望 = %.6f\n", 
              priors$a_x, priors$b_x, priors$sigma_x_sq_hat))
  cat(sprintf("  σ²_y     : InvGamma(%.2f, %.6f), 期望 = %.6f\n", 
              priors$a_y, priors$b_y, priors$sigma_y_sq_hat))
  cat(sprintf("  π        : Dirichlet(%s)\n", 
              paste(sprintf("%.2f", priors$alpha_star), collapse=", ")))
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("2. 模型拟合结果\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  cat("  模型          ELPD        SE      类型\n")
  cat("  ────────────────────────────────────────\n")
  for (m in names(mr_result$loo_results)) {
    elpd <- mr_result$loo_results[[m]]$estimates["elpd_loo", "Estimate"]
    se <- mr_result$loo_results[[m]]$estimates["elpd_loo", "SE"]
    
    if (is.na(se) || !is.finite(se)) {
      pw <- mr_result$loo_results[[m]]$pointwise
      if (is.data.frame(pw)) {
        se <- sqrt(length(pw$elpd_loo)) * sd(pw$elpd_loo, na.rm = TRUE)
      } else if (is.list(pw)) {
        se <- sqrt(length(pw$elpd_loo)) * sd(pw$elpd_loo, na.rm = TRUE)
      } else {
        se <- NA
      }
    }
    
    type <- ifelse(grepl("^Ms", m), "Shared", "Causal")
    
    if (is.na(elpd) || !is.finite(elpd)) {
      cat(sprintf("  %-8s         NA         NA   %s\n", m, type))
    } else if (is.na(se)) {
      cat(sprintf("  %-8s  %9.2f         NA   %s\n", m, elpd, type))
    } else {
      cat(sprintf("  %-8s  %9.2f  %7.2f   %s\n", m, elpd, se, type))
    }
  }
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("3. 阶段I: 因果效应检验\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  s1 <- mr_result$stage1
  cat("  方法          ΔELPD        SE         Z         P值\n")
  cat("  ───────────────────────────────────────────────────────\n")
  cat(sprintf("  Min        %8.3f  %8.3f  %8.3f  %10.4e\n", 
              s1$delta_elpd_min, s1$se_delta, s1$z_min, s1$p_min))
  cat(sprintf("  Max        %8.3f  %8.3f  %8.3f  %10.4e\n", 
              s1$delta_elpd_max, s1$se_delta, s1$z_max, s1$p_max))
  cat(sprintf("  Average    %8.3f  %8.3f  %8.3f  %10.4e\n", 
              s1$delta_elpd_avg, s1$se_delta, s1$z_avg, s1$p_avg))
  
  cat("\n  解释: ΔELPD > 0 且 P < 0.05 支持因果效应\n")
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("4. 阶段II: 因果模型选择\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  s2 <- mr_result$stage2
  cat("  模型     胜场数      θ估计        SD\n")
  cat("  ────────────────────────────────────────\n")
  for (m in names(s2$win_counts)) {
    cat(sprintf("  %-6s     %2d      %8.4f  %8.4f\n", 
                m, s2$win_counts[m], s2$theta_estimates[m], s2$theta_sds[m]))
  }
  
  cat(sprintf("\n  最优模型: %s\n", s2$best_model))
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("5. 最终因果效应估计\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  rec <- mr_result$recommendation
  
  cat(sprintf("  最优模型 (%s):\n", rec$best_model))
  cat(sprintf("    θ = %.4f (SE = %.4f)\n", rec$theta, rec$theta_se))
  cat(sprintf("    95%% CI: [%.4f, %.4f]\n", rec$theta_ci_lower, rec$theta_ci_upper))
  
  cat(sprintf("\n  模型平均:\n"))
  cat(sprintf("    θ_avg = %.4f (SE = %.4f)\n", rec$theta_avg, rec$theta_avg_se))
  
  # 只显示有效的模型权重
  valid_weights <- rec$model_weights[!is.na(rec$model_weights)]
  if (length(valid_weights) > 0) {
    cat(sprintf("    权重: %s\n", 
                paste(sprintf("%s=%.3f", names(valid_weights), valid_weights), 
                      collapse=", ")))
  }
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("6. 假设检验结果\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  cat("  检验类型           Z统计量        P值          结论\n")
  cat("  ───────────────────────────────────────────────────────\n")
  cat(sprintf("  ELPD-based      %9.4f    %10.4e    %s\n", 
              rec$z_elpd, rec$p_elpd, 
              ifelse(rec$p_elpd < 0.05, "显著", "不显著")))
  cat(sprintf("  Wald-type       %9.4f    %10.4e    %s\n", 
              rec$z_wald, rec$p_wald,
              ifelse(rec$p_wald < 0.05, "显著", "不显著")))
  
  cat("\n  注: ELPD-based检验评估因果模型与共享模型的拟合差异\n")
  cat("      Wald-type检验评估 H₀: θ = 0 vs H₁: θ ≠ 0\n")
  
  cat("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
  cat("7. 因果推断结论\n")
  cat("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")
  
  if (rec$causal_evidence) {
    cat("  ✓ 证据支持因果效应\n\n")
    cat("  统计检验:\n")
    cat(sprintf("    ELPD-based: Z = %.4f, P = %.4e (显著)\n", rec$z_elpd, rec$p_elpd))
    cat(sprintf("    Wald-type:  Z = %.4f, P = %.4e %s\n", 
                rec$z_wald, rec$p_wald,
                ifelse(rec$p_wald < 0.05, "(显著)", "(不显著)")))
    
    cat(sprintf("\n  因果效应: θ = %.4f (SE = %.4f)\n", rec$theta, rec$theta_se))
    cat(sprintf("  95%% CI: [%.4f, %.4f]\n", rec$theta_ci_lower, rec$theta_ci_upper))
    
    if (rec$theta > 0) {
      cat("\n  解释: 正向因果效应 - 暴露增加导致结局增加\n")
    } else {
      cat("\n  解释: 负向因果效应 - 暴露增加导致结局减少\n")
    }
  } else {
    cat("  ✗ 证据不支持因果效应\n\n")
    cat("  统计检验:\n")
    cat(sprintf("    ELPD-based: Z = %.4f, P = %.4f (不显著)\n", rec$z_elpd, rec$p_elpd))
    cat(sprintf("    Wald-type:  Z = %.4f, P = %.4f\n", rec$z_wald, rec$p_wald))
    cat("\n  结论: 观察到的关联可能由多效性或共享遗传基础解释\n")
  }
  
  cat("\n################################################################\n\n")
}

################################################################################
# 8. 示例：模拟数据
################################################################################

simulate_mr_data <- function(J = 200, theta_true = 0.3, c_true = 0.1,
                             prop_valid = 0.6, prop_uhp = 0.2, 
                             prop_chp = 0.1, prop_null = 0.1) {
  
  # 组分分配
  components <- sample(1:4, J, replace = TRUE, 
                      prob = c(prop_valid, prop_uhp, prop_chp, 
                              1 - prop_valid - prop_uhp - prop_chp))
  
  # 添加null和direct组分
  n_null <- round(J * prop_null)
  if (n_null > 0) {
    null_idx <- sample(J, n_null)
    components[null_idx] <- 6
  }
  
  # 真实效应
  u_x <- rnorm(J, 0, 0.05)
  u_y_uhp <- rnorm(J, 0, 0.02)
  
  beta_X_true <- u_x
  beta_Y_true <- numeric(J)
  
  for (j in 1:J) {
    if (components[j] == 1) {
      # Valid IV
      beta_Y_true[j] <- theta_true * u_x[j]
    } else if (components[j] == 2) {
      # Valid IV + UHP
      beta_Y_true[j] <- theta_true * u_x[j] + u_y_uhp[j]
    } else if (components[j] == 3) {
      # Valid IV + CHP
      beta_Y_true[j] <- (theta_true + c_true) * u_x[j]
    } else if (components[j] == 4) {
      # Full model
      beta_Y_true[j] <- (theta_true + c_true) * u_x[j] + u_y_uhp[j]
    } else if (components[j] == 5) {
      # Direct effect only
      beta_X_true[j] <- 0
      beta_Y_true[j] <- u_y_uhp[j]
    } else {
      # Null
      beta_X_true[j] <- 0
      beta_Y_true[j] <- 0
    }
  }
  
  # 添加测量误差
  se_X <- runif(J, 0.01, 0.03)
  se_Y <- runif(J, 0.01, 0.03)
  
  beta_X_obs <- beta_X_true + rnorm(J, 0, se_X)
  beta_Y_obs <- beta_Y_true + rnorm(J, 0, se_Y)
  
  return(list(
    beta_X = beta_X_obs,
    beta_Y = beta_Y_obs,
    se_X = se_X,
    se_Y = se_Y,
    components_true = components,
    theta_true = theta_true,
    c_true = c_true
  ))
}

################################################################################
# 9. 运行示例
################################################################################

cat("\n")
cat("████████████████████████████████████████████████████████████████\n")
cat("█                                                              █\n")
cat("█   混合层次贝叶斯孟德尔随机化模型 - 完整实现                  █\n")
cat("█                                                              █\n")
cat("████████████████████████████████████████████████████████████████\n\n")

# 设置随机种子
set.seed(12345)

# 生成模拟数据
cat("生成模拟数据...\n")
sim_data <- simulate_mr_data(
  J = 150,
  theta_true = 0.25,
  c_true = 0.08,
  prop_valid = 0.5,
  prop_uhp = 0.2,
  prop_chp = 0.15,
  prop_null = 0.15
)

cat(sprintf("  SNP数量: %d\n", length(sim_data$beta_X)))
cat(sprintf("  真实因果效应: θ = %.3f\n", sim_data$theta_true))
cat(sprintf("  真实相关多效性: c = %.3f\n\n", sim_data$c_true))

# 运行完整分析
result <- run_mr_mixture_analysis_correct(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0
)

# 生成详细报告
generate_report(result)

# 绘制诊断图
cat("生成诊断图...\n")
plot_diagnostics(result)

cat("\n分析完成！\n\n")