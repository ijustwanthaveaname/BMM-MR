################################################################################
# 完全修复版：后验密度峰选择 + 正确绘图
################################################################################

library(rstan)
library(loo)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

# 修复Stan代码中的错误
stan_model_code <- "
data {
  int<lower=0> J;
  vector[J] beta_X_hat;
  vector[J] beta_Y_hat;
  vector<lower=0>[J] se_X;
  vector<lower=0>[J] se_Y;
  real<lower=-1,upper=1> rho_e;
  
  real<lower=0> sigma_theta_c;
  real<lower=0> a_x;
  real<lower=0> b_x;
  real<lower=0> a_y;
  real<lower=0> b_y;
  vector<lower=0>[6] alpha_pi;
  
  int<lower=0,upper=1> theta_free;
  int<lower=0,upper=1> c_free;
  int<lower=1,upper=6> n_components;
  int<lower=1,upper=6> component_ids[n_components];
}

parameters {
  real theta_raw;
  real c_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  simplex[6] pi;
}

transformed parameters {
  real theta = theta_free ? theta_raw * sigma_theta_c : 0;
  real c = c_free ? c_raw * sigma_theta_c : 0;
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[6];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  matrix[2,2] Sigma_total;
  vector[6] log_lik_components;
  
  theta_raw ~ std_normal();
  c_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  pi ~ dirichlet(alpha_pi);
  
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;
  
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  V[3][1,1] = sigma_x_sq;
  V[3][1,2] = (theta + c) * sigma_x_sq;
  V[3][2,1] = (theta + c) * sigma_x_sq;
  V[3][2,2] = (theta + c) * (theta + c) * sigma_x_sq;
  
  V[4][1,1] = sigma_x_sq;
  V[4][1,2] = (theta + c) * sigma_x_sq;
  V[4][2,1] = (theta + c) * sigma_x_sq;
  V[4][2,2] = (theta + c) * (theta + c) * sigma_x_sq + sigma_y_sq;
  
  V[5][1,1] = epsilon;
  V[5][1,2] = 0;
  V[5][2,1] = 0;
  V[5][2,2] = sigma_y_sq;
  
  V[6][1,1] = epsilon;
  V[6][1,2] = 0;
  V[6][2,1] = 0;
  V[6][2,2] = epsilon;
  
  for (j in 1:J) {
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    for (k in 1:n_components) {
      int comp_id = component_ids[k];
      Sigma_total = V[comp_id] + Sigma_obs;
      log_lik_components[comp_id] = multi_normal_lpdf(beta_hat | [0,0]', Sigma_total);
    }
    
    for (k in 1:6) {
      int is_used = 0;
      for (m in 1:n_components) {
        if (component_ids[m] == k) is_used = 1;
      }
      if (!is_used) log_lik_components[k] = negative_infinity();
    }
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}

generated quantities {
  vector[J] log_lik;
  real epsilon = 1e-4;
  matrix[2,2] V[6];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  matrix[2,2] Sigma_total;
  vector[6] log_lik_components;
  
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;
  
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  V[3][1,1] = sigma_x_sq;
  V[3][1,2] = (theta + c) * sigma_x_sq;
  V[3][2,1] = (theta + c) * sigma_x_sq;
  V[3][2,2] = (theta + c) * (theta + c) * sigma_x_sq;
  
  V[4][1,1] = sigma_x_sq;
  V[4][1,2] = (theta + c) * sigma_x_sq;
  V[4][2,1] = (theta + c) * sigma_x_sq;
  V[4][2,2] = (theta + c) * (theta + c) * sigma_x_sq + sigma_y_sq;
  
  V[5][1,1] = epsilon;
  V[5][1,2] = 0;
  V[5][2,1] = 0;
  V[5][2,2] = sigma_y_sq;
  
  V[6][1,1] = epsilon;
  V[6][1,2] = 0;
  V[6][2,1] = 0;
  V[6][2,2] = epsilon;
  
  for (j in 1:J) {
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    for (k in 1:n_components) {
      int comp_id = component_ids[k];
      Sigma_total = V[comp_id] + Sigma_obs;
      log_lik_components[comp_id] = multi_normal_lpdf(beta_hat | [0,0]', Sigma_total);
    }
    
    for (k in 1:6) {
      int is_used = 0;
      for (m in 1:n_components) {
        if (component_ids[m] == k) is_used = 1;
      }
      if (!is_used) log_lik_components[k] = negative_infinity();
    }
    
    log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
  }
}
"

# 辅助函数（保持不变，简化显示）
compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL, annotate_pleiotropic = NULL) {
  J <- length(beta_X)
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  S_liberal <- which(p_X < 1e-3)
  if (length(S_liberal) >= 5) {
    gamma_max <- max(abs(beta_Y[S_liberal] / beta_X[S_liberal]), na.rm = TRUE)
    sigma_theta_c <- min(gamma_max / 1.96, 2)
  } else { sigma_theta_c <- 1 }
  S_strong <- which(p_X < 5e-8)
  if (length(S_strong) >= 3) {
    sigma_x_sq_hat <- max(var(beta_X[S_strong]) - mean(se_X[S_strong]^2), 1e-6)
    a_x <- 3; b_x <- 2 * sigma_x_sq_hat
  } else { a_x <- 2; b_x <- 0.1; sigma_x_sq_hat <- b_x / (a_x - 1) }
  if (length(S_strong) >= 3) {
    weights <- 1 / se_Y[S_strong]^2; X_mat <- cbind(1, beta_X[S_strong]); W <- diag(weights)
    tryCatch({
      coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[S_strong]
      residuals <- beta_Y[S_strong] - X_mat %*% coef_egger
      mse <- sum(weights * residuals^2) / (length(S_strong) - 2)
      var_coef <- mse * solve(t(X_mat) %*% W %*% X_mat)
      se_intercept <- sqrt(var_coef[1, 1]); alpha_0 <- coef_egger[1]
      z_intercept <- abs(alpha_0 / se_intercept)
      if (z_intercept >= 1.96) {
        sigma_y_hat <- se_intercept * sqrt(sum(weights * beta_X[S_strong]^2))
        a_y <- 2.5; b_y <- 1.5 * sigma_y_hat^2
      } else { a_y <- 2; b_y <- 0.1 }
    }, error = function(e) { a_y <<- 2; b_y <<- 0.1 })
  } else { a_y <- 2; b_y <- 0.1 }
  if (!is.null(annotate_pleiotropic)) {
    n1 <- sum(annotate_pleiotropic)
    alpha_1 <- c(3, 3, 3, 3, 0.5, 0.5); alpha_0 <- c(5, 1, 1, 1, 0.5, 0.5)
    alpha_star <- (n1/J) * alpha_1 + ((J-n1)/J) * alpha_0
  } else { alpha_star <- c(5, 1, 1, 1, 0.5, 0.5) }
  return(list(sigma_theta_c = sigma_theta_c, a_x = a_x, b_x = b_x, 
              sigma_x_sq_hat = sigma_x_sq_hat, a_y = a_y, b_y = b_y, alpha_pi = alpha_star))
}

logSumExp <- function(x) {
  max_x <- max(x[is.finite(x)]); if (!is.finite(max_x)) return(-Inf)
  max_x + log(sum(exp(x - max_x)))
}

compute_V_matrices_safe <- function(theta, c, sigma_x_sq, sigma_y_sq, epsilon = 1e-4) {
  if (!is.finite(theta)) theta <- 0
  if (!is.finite(c)) c <- 0
  if (!is.finite(sigma_x_sq) || sigma_x_sq <= 0) sigma_x_sq <- 1e-6
  if (!is.finite(sigma_y_sq) || sigma_y_sq <= 0) sigma_y_sq <- 1e-6
  list(
    matrix(c(sigma_x_sq, theta*sigma_x_sq, theta*sigma_x_sq, theta^2*sigma_x_sq+epsilon), 2, 2),
    matrix(c(sigma_x_sq, theta*sigma_x_sq, theta*sigma_x_sq, theta^2*sigma_x_sq+sigma_y_sq), 2, 2),
    matrix(c(sigma_x_sq, (theta+c)*sigma_x_sq, (theta+c)*sigma_x_sq, (theta+c)^2*sigma_x_sq+epsilon), 2, 2),
    matrix(c(sigma_x_sq, (theta+c)*sigma_x_sq, (theta+c)*sigma_x_sq, (theta+c)^2*sigma_x_sq+sigma_y_sq), 2, 2),
    matrix(c(epsilon, 0, 0, sigma_y_sq), 2, 2),
    matrix(c(epsilon, 0, 0, epsilon), 2, 2)
  )
}

quick_model_score <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, priors, model_config) {
  J <- length(beta_X)
  if (model_config$theta_free) {
    valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & is.finite(se_X) & is.finite(se_Y) &
                 se_X > 0 & se_Y > 0 & abs(beta_X) > 1e-10
    if (sum(valid_idx) < 5) return(-Inf)
    weights <- 1 / (se_Y[valid_idx]^2)
    theta_init <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / sum(weights * beta_X[valid_idx]^2)
    if (!is.finite(theta_init)) theta_init <- 0 else theta_init <- max(min(theta_init, 2), -2)
  } else { theta_init <- 0 }
  sigma_x_sq <- max(priors$b_x / (priors$a_x - 1), 1e-6)
  sigma_y_sq <- max(priors$b_y / (priors$a_y - 1), 1e-6)
  pi_vec <- priors$alpha_pi / sum(priors$alpha_pi)
  V_list <- compute_V_matrices_safe(theta_init, 0, sigma_x_sq, sigma_y_sq)
  log_lik_total <- 0; n_valid <- 0
  for (j in 1:J) {
    if (!is.finite(beta_X[j]) || !is.finite(beta_Y[j]) || !is.finite(se_X[j]) || !is.finite(se_Y[j]) ||
        se_X[j] <= 0 || se_Y[j] <= 0) next
    beta_hat_j <- c(beta_X[j], beta_Y[j])
    Sigma_obs_j <- matrix(c(se_X[j]^2, rho_e*se_X[j]*se_Y[j], rho_e*se_X[j]*se_Y[j], se_Y[j]^2), 2, 2)
    log_lik_components <- rep(-Inf, 6)
    for (k in model_config$components) {
      Sigma_total <- V_list[[k]] + Sigma_obs_j
      eig <- eigen(Sigma_total, symmetric = TRUE)
      if (any(eig$values < 1e-10)) Sigma_total <- Sigma_total + diag(1e-7, 2)
      det_sigma <- det(Sigma_total)
      if (!is.finite(det_sigma) || det_sigma <= 0) { log_lik_components[k] <- -1e10; next }
      tryCatch({
        sigma_inv <- solve(Sigma_total); diff <- beta_hat_j - c(0, 0)
        mahal <- as.numeric(t(diff) %*% sigma_inv %*% diff)
        log_lik_components[k] <- -0.5 * (2*log(2*pi) + log(det_sigma) + mahal)
        if (!is.finite(log_lik_components[k])) log_lik_components[k] <- -1e10
      }, error = function(e) { log_lik_components[k] <<- -1e10 })
    }
    log_mix <- logSumExp(log(pi_vec) + log_lik_components)
    if (is.finite(log_mix)) { log_lik_total <- log_lik_total + log_mix; n_valid <- n_valid + 1 }
  }
  if (n_valid < J * 0.5) return(-Inf)
  return(log_lik_total)
}

################################################################################
# 修复的峰值选择：正确使用密度而非GMM概率
################################################################################

check_posterior_modality_and_select_peak <- function(fit, model_config) {
  
  samples_array <- extract(fit, permuted = FALSE)
  n_chains <- dim(samples_array)[2]
  n_iter <- dim(samples_array)[1]
  
  params_to_check <- character(0)
  if (model_config$theta_free) params_to_check <- c(params_to_check, "theta")
  if (model_config$c_free) params_to_check <- c(params_to_check, "c")
  
  if (length(params_to_check) == 0) {
    return(list(has_multimodality = FALSE, all_samples = list(), selected_samples = list(), mode_info = list()))
  }
  
  cat("\n===== POSTERIOR MODALITY CHECK =====\n")
  cat(sprintf("Checking: %s\n", paste(params_to_check, collapse=", ")))
  
  param_results <- list()
  has_any_multimodality <- FALSE
  all_samples_storage <- list()
  
  for (param in params_to_check) {
    cat(sprintf("\n--- %s ---\n", param))
    
    all_samples <- as.vector(samples_array[,,param])
    all_samples_storage[[param]] <- all_samples  # 保存全部样本用于绘图
    
    # 使用GMM检测模态数
    bic_values <- numeric(3)
    gmm_models <- list()
    
    for (k in 1:3) {
      tryCatch({
        gmm <- Mclust(all_samples, G = k, verbose = FALSE)
        bic_values[k] <- gmm$bic
        gmm_models[[k]] <- gmm
      }, error = function(e) { bic_values[k] <- -Inf })
    }
    
    best_k <- which.max(bic_values)
    cat(sprintf("Detected %d mode(s) via GMM-BIC\n", best_k))
    
    if (best_k > 1) {
      has_any_multimodality <- TRUE
      gmm <- gmm_models[[best_k]]
      
      # 关键修复：使用KDE在GMM均值处评估密度
      mode_info_list <- list()
      
      for (mode in 1:best_k) {
        mode_mean <- gmm$parameters$mean[mode]
        mode_var <- gmm$parameters$variance$sigmasq[mode]
        
        # 方法1：使用KDE在模态中心评估密度
        dens <- density(all_samples, n = 512)
        # 找到最接近mode_mean的密度值
        closest_idx <- which.min(abs(dens$x - mode_mean))
        peak_density <- dens$y[closest_idx]
        
        # 方法2：提取属于该模态的样本（用于统计）
        # 计算每个样本到各模态中心的距离
        distances_to_modes <- sapply(1:best_k, function(m) {
          abs(all_samples - gmm$parameters$mean[m])
        })
        # 分配到最近的模态
        mode_assignment <- apply(distances_to_modes, 1, which.min)
        mode_samples <- all_samples[mode_assignment == mode]
        
        mode_info_list[[mode]] <- list(
          samples = mode_samples,
          mean = mode_mean,
          sd = sqrt(mode_var),
          peak_density = peak_density,
          proportion = length(mode_samples) / length(all_samples)
        )
        
        cat(sprintf("  Mode %d: mean=%.4f, SD=%.4f, KDE.peak=%.2f, prop=%.1f%%\n",
                    mode, mode_mean, sqrt(mode_var), peak_density, 
                    length(mode_samples)/length(all_samples)*100))
      }
      
      # 选择KDE峰值密度最高的模态
      peak_densities <- sapply(mode_info_list, function(x) x$peak_density)
      best_mode <- which.max(peak_densities)
      
      cat(sprintf(">>> SELECTED Mode %d (highest KDE peak density=%.2f)\n", 
                  best_mode, peak_densities[best_mode]))
      
      param_results[[param]] <- list(
        multimodal = TRUE,
        n_modes = best_k,
        selected_mode = best_mode,
        selected_samples = mode_info_list[[best_mode]]$samples,
        mode_info = mode_info_list
      )
      
    } else {
      cat("Unimodal posterior\n")
      param_results[[param]] <- list(
        multimodal = FALSE,
        selected_samples = all_samples
      )
    }
  }
  
  return(list(
    has_multimodality = has_any_multimodality,
    param_results = param_results,
    params_checked = params_to_check,
    all_samples = all_samples_storage  # 返回全部样本用于绘图
  ))
}

check_convergence_smart <- function(fit, model_name = "") {
  cat(sprintf("\n===== %s Convergence Diagnostics =====\n", model_name))
  summary_fit <- summary(fit)$summary
  key_params <- c("theta", "c", "sigma_x_sq", "sigma_y_sq")
  key_params <- key_params[key_params %in% rownames(summary_fit)]
  if (length(key_params) == 0) return(list(converged = FALSE, issues = "No key parameters found"))
  rhat_vals <- summary_fit[key_params, "Rhat"]
  n_eff_vals <- summary_fit[key_params, "n_eff"]
  issues <- character(0)
  if (any(is.na(rhat_vals))) issues <- c(issues, "Rhat contains NA")
  if (any(rhat_vals > 1.1, na.rm = TRUE)) {
    bad_params <- names(which(rhat_vals > 1.1))
    issues <- c(issues, sprintf("Rhat > 1.1: %s", paste(bad_params, collapse=", ")))
  }
  if (any(n_eff_vals < 100, na.rm = TRUE)) {
    bad_params <- names(which(n_eff_vals < 100))
    issues <- c(issues, sprintf("ESS < 100: %s", paste(bad_params, collapse=", ")))
  }
  converged <- length(issues) == 0
  if (!converged) {
    cat("[WARNING]:\n")
    for (issue in issues) cat(sprintf("  - %s\n", issue))
  } else {
    cat("[OK] Rhat < 1.1, ESS sufficient\n")
  }
  cat("\n>>> Will check posterior modality regardless of Rhat\n")
  return(list(converged = converged, issues = issues))
}

get_good_initial_values <- function(beta_X, beta_Y, se_X, se_Y, priors, model_config, n_chains = 8) {
  if (model_config$theta_free) {
    valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & se_X > 0 & se_Y > 0
    if (sum(valid_idx) >= 5) {
      weights <- 1 / (se_Y[valid_idx]^2)
      theta_ivw <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / sum(weights * beta_X[valid_idx]^2)
      if (!is.finite(theta_ivw)) theta_ivw <- 0 else theta_ivw <- max(min(theta_ivw, 2), -2)
    } else { theta_ivw <- 0 }
  } else { theta_ivw <- 0 }
  init_list <- lapply(1:n_chains, function(chain_id) {
    if (chain_id <= n_chains/4) theta_init <- theta_ivw + rnorm(1, -0.3, 0.1)
    else if (chain_id <= n_chains/2) theta_init <- theta_ivw + rnorm(1, 0, 0.1)
    else if (chain_id <= 3*n_chains/4) theta_init <- theta_ivw + rnorm(1, 0.3, 0.1)
    else theta_init <- theta_ivw + rnorm(1, 0.6, 0.1)
    list(theta_raw = theta_init / priors$sigma_theta_c, c_raw = rnorm(1, 0, 0.2),
         sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
         sigma_y_sq = abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2)),
         pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi)))
  })
  return(init_list)
}

fit_mr_model_mcmc <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, priors, model_config,
                              n_chains = 8, iter = 2000, warmup = 1000) {
  J <- length(beta_X); component_ids <- model_config$components; n_components <- length(component_ids)
  stan_data <- list(J = J, beta_X_hat = beta_X, beta_Y_hat = beta_Y, se_X = se_X, se_Y = se_Y, rho_e = rho_e,
                    sigma_theta_c = priors$sigma_theta_c, a_x = priors$a_x, b_x = priors$b_x,
                    a_y = priors$a_y, b_y = priors$b_y, alpha_pi = priors$alpha_pi,
                    theta_free = as.integer(model_config$theta_free), c_free = as.integer(model_config$c_free),
                    n_components = n_components, component_ids = component_ids)
  init_values <- get_good_initial_values(beta_X, beta_Y, se_X, se_Y, priors, model_config, n_chains)
  fit <- stan(model_code = stan_model_code, data = stan_data, iter = iter, warmup = warmup, chains = n_chains,
              cores = min(n_chains, parallel::detectCores()), init = init_values,
              control = list(adapt_delta = 0.95, max_treedepth = 12), verbose = FALSE, refresh = 0)
  return(fit)
}

compute_loo_all_chains <- function(fit) {
  log_lik_all <- extract_log_lik(fit, "log_lik")
  return(loo(log_lik_all))
}

run_complete_mr_analysis <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, p_X = NULL,
                                     annotate_pleiotropic = NULL, n_chains = 8, iter = 2000, warmup = 1000) {
  cat("==================================================\n")
  cat("MR Analysis with Posterior Modality Check\n")
  cat("==================================================\n\n")
  
  cat("Step 1: Computing empirical priors...\n")
  priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X, annotate_pleiotropic)
  cat(sprintf("  sigma(theta,c) = %.4f\n", priors$sigma_theta_c))
  cat(sprintf("  E[sigma^2_x] = %.6f\n", priors$b_x / priors$a_x))
  cat(sprintf("  E[sigma^2_y] = %.6f\n", priors$b_y / priors$a_y))
  
  models <- list(
    Ms1 = list(theta_free = FALSE, c_free = FALSE, components = c(5, 6)),
    Ms2 = list(theta_free = FALSE, c_free = FALSE, components = c(2, 5, 6)),
    Ms3 = list(theta_free = FALSE, c_free = TRUE, components = c(3, 5, 6)),
    Ms4 = list(theta_free = FALSE, c_free = TRUE, components = c(2, 3, 4, 5, 6)),
    Mc1 = list(theta_free = TRUE, c_free = FALSE, components = c(1, 5, 6)),
    Mc2 = list(theta_free = TRUE, c_free = FALSE, components = c(1, 2, 5, 6)),
    Mc3 = list(theta_free = TRUE, c_free = TRUE, components = c(1, 3, 5, 6)),
    Mc4 = list(theta_free = TRUE, c_free = TRUE, components = c(1, 2, 3, 4, 5, 6))
  )
  shared_models <- c("Ms1", "Ms2", "Ms3", "Ms4")
  causal_models <- c("Mc1", "Mc2", "Mc3", "Mc4")
  
  cat("\nStep 2: VI screening...\n")
  vi_scores <- list()
  for (model_name in names(models)) {
    score <- quick_model_score(beta_X, beta_Y, se_X, se_Y, rho_e, priors, models[[model_name]])
    vi_scores[[model_name]] <- score
    if (is.finite(score)) cat(sprintf("  [VI] %s: ELPD ~ %.2f\n", model_name, score))
    else cat(sprintf("  [VI] %s: ELPD ~ -Inf\n", model_name))
  }
  vi_scores_shared <- sapply(shared_models, function(m) vi_scores[[m]])
  vi_scores_causal <- sapply(causal_models, function(m) vi_scores[[m]])
  valid_shared <- shared_models[is.finite(vi_scores_shared)]
  valid_causal <- causal_models[is.finite(vi_scores_causal)]
  if (length(valid_shared) == 0 || length(valid_causal) == 0) stop("VI screening failed")
  best_ms <- valid_shared[which.max(vi_scores_shared[valid_shared])]
  best_mc <- valid_causal[which.max(vi_scores_causal[valid_causal])]
  cat(sprintf("\nOK Selected:\n"))
  cat(sprintf("  Best shared: %s (ELPD~%.2f)\n", best_ms, vi_scores[[best_ms]]))
  cat(sprintf("  Best causal: %s (ELPD~%.2f)\n", best_mc, vi_scores[[best_mc]]))
  
  cat("\nStep 3: MCMC estimation...\n")
  fits <- list(); modality_check <- list()
  
  cat(sprintf("\n--- Fitting %s ---\n", best_ms))
  fits[[best_ms]] <- fit_mr_model_mcmc(beta_X, beta_Y, se_X, se_Y, rho_e, priors, models[[best_ms]],
                                       n_chains = n_chains, iter = iter, warmup = warmup)
  check_convergence_smart(fits[[best_ms]], best_ms)
  modality_check[[best_ms]] <- check_posterior_modality_and_select_peak(fits[[best_ms]], models[[best_ms]])
  
  cat(sprintf("\n--- Fitting %s ---\n", best_mc))
  fits[[best_mc]] <- fit_mr_model_mcmc(beta_X, beta_Y, se_X, se_Y, rho_e, priors, models[[best_mc]],
                                       n_chains = n_chains, iter = iter, warmup = warmup)
  check_convergence_smart(fits[[best_mc]], best_mc)
  modality_check[[best_mc]] <- check_posterior_modality_and_select_peak(fits[[best_mc]], models[[best_mc]])
  
  cat("\nStep 4: Computing LOO (all chains)...\n")
  loo_ms <- compute_loo_all_chains(fits[[best_ms]])
  loo_mc <- compute_loo_all_chains(fits[[best_mc]])
  elpd_ms <- loo_ms$estimates["elpd_loo", "Estimate"]
  elpd_mc <- loo_mc$estimates["elpd_loo", "Estimate"]
  cat(sprintf("  %s ELPD = %.2f\n", best_ms, elpd_ms))
  cat(sprintf("  %s ELPD = %.2f\n", best_mc, elpd_mc))
  
  cat("\nStep 5: Extracting parameters from high-density peaks...\n")
  mc_modality <- modality_check[[best_mc]]
  
  if ("theta" %in% mc_modality$params_checked) {
    theta_samples <- mc_modality$param_results[["theta"]]$selected_samples
  } else {
    theta_samples <- as.vector(extract(fits[[best_mc]], "theta")$theta)
  }
  
  if ("c" %in% mc_modality$params_checked) {
    c_samples <- mc_modality$param_results[["c"]]$selected_samples
  } else {
    c_samples <- as.vector(extract(fits[[best_mc]], "c")$c)
  }
  
  theta_mean <- mean(theta_samples); theta_sd <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  c_mean <- mean(c_samples); c_sd <- sd(c_samples)
  c_ci <- quantile(c_samples, c(0.025, 0.975))
  
  pw_ms <- loo_ms$pointwise[, "elpd_loo"]; pw_mc <- loo_mc$pointwise[, "elpd_loo"]
  pw_diff <- pw_mc - pw_ms
  delta_elpd <- sum(pw_diff); se_delta <- sqrt(length(pw_diff)) * sd(pw_diff)
  z_elpd <- delta_elpd / se_delta; p_elpd <- pnorm(z_elpd, lower.tail = FALSE)
  
  cat("\n==================================================\n")
  cat("Stage I: Causal Effect Test\n")
  cat("==================================================\n")
  cat(sprintf("Delta-ELPD = %.4f (SE=%.4f)\n", delta_elpd, se_delta))
  cat(sprintf("Z = %.4f, P = %.4e %s\n", z_elpd, p_elpd, ifelse(p_elpd < 0.05, "***", "")))
  
  cat("\n==================================================\n")
  cat("Stage II: Parameter Estimation (High-Density Peaks)\n")
  cat("==================================================\n")
  
  if (mc_modality$has_multimodality) {
    cat(">>> Multimodal posteriors detected\n")
    cat(">>> Using samples from highest KDE density peaks\n\n")
  }
  
  cat(sprintf("theta = %.4f (SD=%.4f)\n", theta_mean, theta_sd))
  cat(sprintf("95%% CI: [%.4f, %.4f]\n", theta_ci[1], theta_ci[2]))
  if (models[[best_mc]]$c_free) {
    cat(sprintf("\nc = %.4f (SD=%.4f)\n", c_mean, c_sd))
    cat(sprintf("95%% CI: [%.4f, %.4f]\n", c_ci[1], c_ci[2]))
  }
  
  z_wald <- theta_mean / theta_sd; p_wald <- 2 * pnorm(-abs(z_wald))
  cat(sprintf("\nWald: Z=%.4f, P=%.4e %s\n", z_wald, p_wald, ifelse(p_wald < 0.05, "***", "")))
  causal_evidence <- (p_elpd < 0.05) || (p_wald < 0.05)
  
  cat("\n==================================================\n")
  cat("Causal Inference Conclusion\n")
  cat("==================================================\n")
  cat(sprintf("%s\n", ifelse(causal_evidence, "OK Evidence supports causal effect", "X No evidence for causal effect")))
  
  return(list(priors = priors, best_ms = best_ms, best_mc = best_mc, fits = fits,
              modality_check = modality_check, loo = list(ms = loo_ms, mc = loo_mc),
              stage1 = list(delta_elpd = delta_elpd, se_delta = se_delta, z_elpd = z_elpd, p_elpd = p_elpd),
              stage2 = list(theta_mean = theta_mean, theta_sd = theta_sd, theta_ci = theta_ci,
                           c_mean = c_mean, c_sd = c_sd, c_ci = c_ci,
                           theta_samples = theta_samples, c_samples = c_samples),
              causal_evidence = causal_evidence))
}

# 修复的绘图函数：使用全部样本绘图
# 修复的绘图函数：跳过scatter plot
plot_full_diagnostic_panel <- function(result) {
  fit <- result$fits[[result$best_mc]]
  par(mfrow = c(3, 3), mar = c(4, 4, 2, 1))
  
  samples_array <- extract(fit, permuted = FALSE)
  n_chains <- dim(samples_array)[2]
  colors_chain <- rainbow(n_chains)
  
  # 使用全部样本绘图以显示多峰
  all_theta <- as.vector(samples_array[,,"theta"])
  all_c <- as.vector(samples_array[,,"c"])
  
  # 图1: Theta trace
  plot(1, type = "n", xlim = c(0, dim(samples_array)[1]), ylim = range(all_theta),
       main = "theta Trace", xlab = "Iteration", ylab = "theta")
  for (chain in 1:n_chains) {
    lines(samples_array[, chain, "theta"], col = colors_chain[chain], lwd = 0.5)
  }
  abline(h = result$stage2$theta_mean, col = "red", lwd = 2)
  
  # 图2: Theta posterior (全部样本，显示多峰)
  hist(all_theta, breaks = 50, col = "lightblue", border = "white",
       main = "theta Posterior (All Chains)", xlab = "theta", freq = FALSE)
  abline(v = result$stage2$theta_mean, col = "red", lwd = 2, lty = 1)
  abline(v = result$stage2$theta_ci, col = "red", lty = 2)
  abline(v = 0, col = "gray", lty = 2)
  text(result$stage2$theta_mean, par("usr")[4]*0.9, 
       sprintf("Selected: %.3f", result$stage2$theta_mean), pos = 4, col = "red", cex = 0.8)
  
  # 图3: Theta ACF (选中峰的样本)
  if (length(result$stage2$theta_samples) > 10) {
    acf(result$stage2$theta_samples, main = "theta ACF (Selected Peak)", lag.max = 30)
  } else {
    plot.new()
    text(0.5, 0.5, "Insufficient theta samples for ACF")
  }
  
  # 图4: C trace
  plot(1, type = "n", xlim = c(0, dim(samples_array)[1]), ylim = range(all_c),
       main = "c Trace", xlab = "Iteration", ylab = "c")
  for (chain in 1:n_chains) {
    lines(samples_array[, chain, "c"], col = colors_chain[chain], lwd = 0.5)
  }
  abline(h = result$stage2$c_mean, col = "red", lwd = 2)
  
  # 图5: C posterior (全部样本，显示多峰)
  hist(all_c, breaks = 50, col = "lightgreen", border = "white",
       main = "c Posterior (All Chains)", xlab = "c", freq = FALSE)
  abline(v = result$stage2$c_mean, col = "red", lwd = 2, lty = 1)
  abline(v = result$stage2$c_ci, col = "red", lty = 2)
  abline(v = 0, col = "gray", lty = 2)
  text(result$stage2$c_mean, par("usr")[4]*0.9, 
       sprintf("Selected: %.3f", result$stage2$c_mean), pos = 4, col = "red", cex = 0.8)
  
  # 图6: C ACF (选中峰的样本)
  if (length(result$stage2$c_samples) > 10) {
    acf(result$stage2$c_samples, main = "c ACF (Selected Peak)", lag.max = 30)
  } else {
    plot.new()
    text(0.5, 0.5, "Insufficient c samples for ACF")
  }
  
  # 图7: 跳过scatter plot，显示theta的选中峰分布
  hist(result$stage2$theta_samples, breaks = 30, 
       col = "skyblue", border = "white",
       main = "theta (Selected Peak Only)", 
       xlab = "theta", freq = FALSE)
  abline(v = result$stage2$theta_mean, col = "red", lwd = 2)
  abline(v = result$stage2$theta_ci, col = "red", lty = 2)
  legend("topright", c("Mean", "95% CI"), 
         col = "red", lty = c(1, 2), lwd = c(2, 1), cex = 0.8)
  
  # 图8: c的选中峰分布
  hist(result$stage2$c_samples, breaks = 30, 
       col = "lightgreen", border = "white",
       main = "c (Selected Peak Only)", 
       xlab = "c", freq = FALSE)
  abline(v = result$stage2$c_mean, col = "red", lwd = 2)
  abline(v = result$stage2$c_ci, col = "red", lty = 2)
  legend("topright", c("Mean", "95% CI"), 
         col = "red", lty = c(1, 2), lwd = c(2, 1), cex = 0.8)
  
  # 图9: ELPD comparison
  tryCatch({
    elpd_ms <- as.numeric(result$loo$ms$estimates["elpd_loo", "Estimate"])
    elpd_mc <- as.numeric(result$loo$mc$estimates["elpd_loo", "Estimate"])
    if (!is.na(elpd_ms) && !is.na(elpd_mc)) {
      bp <- barplot(c(elpd_ms, elpd_mc), 
                    names.arg = c(result$best_ms, result$best_mc),
                    col = c("red", "blue"), 
                    main = "ELPD Comparison", 
                    ylab = "ELPD", las = 1)
      text(bp, c(elpd_ms, elpd_mc), 
           labels = sprintf("%.1f", c(elpd_ms, elpd_mc)), 
           pos = 3, cex = 0.8)
    }
  }, error = function(e) { 
    plot.new()
    text(0.5, 0.5, "ELPD unavailable") 
  })
  
  par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)
  
  cat("\n>>> Plotting completed (9 panels)\n")
}

simulate_mr_data <- function(J = 150, theta_true = 0.25, c_true = 1.0,
                             prop_valid = 0.5, prop_uhp = 0.2, prop_chp = 0.15, prop_null = 0.15) {
  components <- sample(1:4, J, replace = TRUE, 
                      prob = c(prop_valid, prop_uhp, prop_chp, 1 - prop_valid - prop_uhp - prop_chp))
  n_null <- round(J * prop_null)
  if (n_null > 0) { null_idx <- sample(J, n_null); components[null_idx] <- 6 }
  u_x <- rnorm(J, 0, 0.05); u_y_uhp <- rnorm(J, 0, 0.02)
  beta_X_true <- u_x; beta_Y_true <- numeric(J)
  for (j in 1:J) {
    if (components[j] == 1) beta_Y_true[j] <- theta_true * u_x[j]
    else if (components[j] == 2) beta_Y_true[j] <- theta_true * u_x[j] + u_y_uhp[j]
    else if (components[j] == 3) beta_Y_true[j] <- (theta_true + c_true) * u_x[j]
    else if (components[j] == 4) beta_Y_true[j] <- (theta_true + c_true) * u_x[j] + u_y_uhp[j]
    else if (components[j] == 5) { beta_X_true[j] <- 0; beta_Y_true[j] <- u_y_uhp[j] }
    else { beta_X_true[j] <- 0; beta_Y_true[j] <- 0 }
  }
  se_X <- runif(J, 0.01, 0.03); se_Y <- runif(J, 0.01, 0.03)
  beta_X_obs <- beta_X_true + rnorm(J, 0, se_X)
  beta_Y_obs <- beta_Y_true + rnorm(J, 0, se_Y)
  return(list(beta_X = beta_X_obs, beta_Y = beta_Y_obs, se_X = se_X, se_Y = se_Y,
              components_true = components, theta_true = theta_true, c_true = c_true))
}

# 运行
set.seed(12345)
sim_data <- simulate_mr_data(J = 150, theta_true = 0, c_true = 0)
cat(sprintf("True parameters: theta = %.3f, c = %.3f\n\n", sim_data$theta_true, sim_data$c_true))

result <- run_complete_mr_analysis(
  beta_X = sim_data$beta_X, beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X, se_Y = sim_data$se_Y, rho_e = 0,
  n_chains = 8, iter = 3000, warmup = 1000
)

cat("\n===== Analysis Complete =====\n")
plot_full_diagnostic_panel(result)