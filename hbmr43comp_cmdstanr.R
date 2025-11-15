################################################################################
# 完整版：3/4成分MR模型比较（使用ELPD + cmdstanr加速版）
################################################################################

library(cmdstanr)
library(posterior)
library(bayesplot)
library(loo)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)
library(future)
library(future.apply)

# 检查cmdstan安装
if (!file.exists(cmdstan_path())) {
  cat("CmdStan not found. Installing...\n")
  install_cmdstan()
}

# 设置并行核心数
options(mc.cores = parallel::detectCores())

################################################################################
# Stan模型定义
################################################################################

# 3成分模型：Valid, Valid+UHP, NULL/UHP only
stan_model_3comp <- "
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
  vector<lower=0>[3] alpha_pi;
}

parameters {
  real theta_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  simplex[3] pi;
}

transformed parameters {
  real theta = theta_raw * sigma_theta_c;
}

model {
  real epsilon = 1e-6;
  array[3] matrix[2,2] V;
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[3] log_lik_components;
  
  theta_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  pi ~ dirichlet(alpha_pi);
  
  // 组件1: Valid (无UHP)
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;
  
  // 组件2: Valid+UHP
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  // 组件3: NULL/UHP only
  V[3][1,1] = epsilon;
  V[3][1,2] = 0;
  V[3][2,1] = 0;
  V[3][2,2] = sigma_y_sq;
  
  for (j in 1:J) {
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    for (k in 1:3) {
      log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
    }
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}

generated quantities {
  vector[J] log_lik;
  
  for (j in 1:J) {
    vector[2] beta_hat;
    matrix[2,2] Sigma_obs;
    vector[3] log_lik_components;
    array[3] matrix[2,2] V;
    real epsilon = 1e-6;
    
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    // 组件1: Valid (无UHP)
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq;
    
    // 组件2: Valid+UHP
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = theta * sigma_x_sq;
    V[2][2,1] = theta * sigma_x_sq;
    V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
    
    // 组件3: NULL/UHP only
    V[3][1,1] = epsilon;
    V[3][1,2] = 0;
    V[3][2,1] = 0;
    V[3][2,2] = sigma_y_sq;
    
    for (k in 1:3) {
      log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
    }
    
    log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
  }
}
"

# 4组件Stan模型
stan_model_4comp <- "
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
  real<lower=0> a_tilde_c;
  real<lower=0> b_tilde_c;
  vector<lower=0>[4] alpha_pi;
}

parameters {
  real theta_raw;
  real beta2_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  real<lower=0> sigma_tilde_c_sq;
  simplex[4] pi;
}

transformed parameters {
  real theta = theta_raw * sigma_theta_c;
  real beta2 = beta2_raw * sigma_theta_c;
  real delta = beta2 - theta;
  
  real<lower=0> tau1_sq = sigma_y_sq;
  real<lower=tau1_sq> tau2_sq = sigma_y_sq + sigma_tilde_c_sq;
}

model {
  real epsilon = 1e-6;
  array[4] matrix[2,2] V;
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[4] log_lik_components;
  
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // 组件1: Valid IVs (无UHP)
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;
  
  // 组件2: Valid IVs with UHP
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  // 组件3: IVs with CHP (可能有UHP)
  V[3][1,1] = sigma_x_sq;
  V[3][1,2] = beta2 * sigma_x_sq;
  V[3][2,1] = beta2 * sigma_x_sq;
  V[3][2,2] = beta2 * beta2 * sigma_x_sq + tau2_sq;
  
  // 组件4: Null/UHP only
  V[4][1,1] = epsilon;
  V[4][1,2] = 0;
  V[4][2,1] = 0;
  V[4][2,2] = sigma_y_sq;
  
  for (j in 1:J) {
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    for (k in 1:4) {
      log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
    }
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}

generated quantities {
  vector[J] log_lik;
  
  for (j in 1:J) {
    vector[2] beta_hat;
    matrix[2,2] Sigma_obs;
    vector[4] log_lik_components;
    array[4] matrix[2,2] V;
    real epsilon = 1e-6;
    
    beta_hat[1] = beta_X_hat[j];
    beta_hat[2] = beta_Y_hat[j];
    
    Sigma_obs[1,1] = se_X[j]^2;
    Sigma_obs[1,2] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,1] = rho_e * se_X[j] * se_Y[j];
    Sigma_obs[2,2] = se_Y[j]^2;
    
    // 组件1: Valid IVs
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq;
    
    // 组件2: Valid+UHP
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = theta * sigma_x_sq;
    V[2][2,1] = theta * sigma_x_sq;
    V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
    
    // 组件3: Valid+UHP+CHP
    V[3][1,1] = sigma_x_sq;
    V[3][1,2] = beta2 * sigma_x_sq;
    V[3][2,1] = beta2 * sigma_x_sq;
    V[3][2,2] = beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq;
    
    // 组件4: NULL
    V[4][1,1] = epsilon;
    V[4][1,2] = 0;
    V[4][2,1] = 0;
    V[4][2,2] = sigma_y_sq;
    
    for (k in 1:4) {
      log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
    }
    
    log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
  }
}
"

################################################################################
# 编译Stan模型（全局，避免重复编译）
################################################################################

compile_stan_models <- function(force_recompile = FALSE) {
  cat("\n===== Compiling Stan Models =====\n")
  
  # 创建临时目录
  stan_dir <- tempdir()
  
  # 3成分模型
  model_3comp_file <- file.path(stan_dir, "mr_3comp.stan")
  writeLines(stan_model_3comp, model_3comp_file)
  cat("Compiling 3-component model...\n")
  model_3comp <- cmdstan_model(model_3comp_file, force_recompile = force_recompile)
  
  # 4成分模型
  model_4comp_file <- file.path(stan_dir, "mr_4comp.stan")
  writeLines(stan_model_4comp, model_4comp_file)
  cat("Compiling 4-component model...\n")
  model_4comp <- cmdstan_model(model_4comp_file, force_recompile = force_recompile)
  
  cat("Compilation complete!\n")
  
  return(list(
    model_3comp = model_3comp,
    model_4comp = model_4comp
  ))
}

################################################################################
# 稳健LOO计算（自动处理高Pareto k值）
################################################################################

compute_robust_loo <- function(fit, log_lik_matrix, k_threshold = 0.7, 
                               reloo_threshold = 0.1) {
  
  cat("\nComputing LOO-CV...\n")
  
  # 初始LOO计算
  loo_result <- loo(log_lik_matrix)
  
  # 检查Pareto k
  k_vals <- loo_result$diagnostics$pareto_k
  n_high_k <- sum(k_vals > k_threshold)
  prop_high_k <- n_high_k / length(k_vals)
  
  if (n_high_k > 0) {
    cat(sprintf("  Warning: %d observations (%.1f%%) with Pareto k > %.1f\n", 
                n_high_k, 100*prop_high_k, k_threshold))
    
    # 如果问题严重，使用更稳健的方法
    if (prop_high_k > reloo_threshold) {
      cat("\n  → Applying robust estimation method...\n")
      
      if (prop_high_k > 0.2) {
        # 问题很严重(>20%)
        cat("    High proportion of problematic observations\n")
        cat("    Using moment matching (this may take a minute)...\n")
      } else {
        # 问题中等(10-20%)
        cat("    Using moment matching for problematic observations...\n")
      }
      
      tryCatch({
        # 使用loo_moment_match进行稳健估计
        # 这是推荐的方法，比K-fold更高效
        loo_result <- loo_moment_match(fit, loo = loo_result, 
                                       unconstrain_pars = TRUE)
        
        # 重新检查
        k_vals_new <- loo_result$diagnostics$pareto_k
        n_high_k_new <- sum(k_vals_new > k_threshold)
        
        if (n_high_k_new < n_high_k) {
          cat(sprintf("    ✓ Improved: %d → %d problematic observations\n", 
                      n_high_k, n_high_k_new))
        } else {
          cat("    Note: Some observations still have high k values\n")
          cat("    Consider checking for outliers or model misspecification\n")
        }
        
        # 如果还有很多问题
        if (n_high_k_new > 0.1 * length(k_vals)) {
          cat("\n    ⚠ Still >10% problematic observations after correction\n")
          cat("    Recommendations:\n")
          cat("      1. Check for data outliers\n")
          cat("      2. Consider alternative model specifications\n")
          cat("      3. Use results with caution\n")
        }
        
      }, error = function(e) {
        cat("    Warning: Robust estimation failed\n")
        cat("    Error:", e$message, "\n")
        cat("    Continuing with original LOO\n")
        cat("    → Use results with caution, LOO may be unreliable\n")
      })
      
    } else {
      cat("    Note: Impact is minor (< 10%), continuing with standard LOO\n")
      cat("    LOO estimates should be reasonably reliable\n")
    }
  } else {
    cat("    ✓ All Pareto k values < 0.7 (excellent)\n")
  }
  
  # 最终报告
  cat(sprintf("  ELPD = %.2f (SE = %.2f)\n", 
              loo_result$estimates["elpd_loo", "Estimate"],
              loo_result$estimates["elpd_loo", "SE"]))
  
  return(loo_result)
}

################################################################################
# 自适应阈值函数（保持不变）
################################################################################

determine_adaptive_thresholds <- function(p_X, p_Y, 
                                         user_pval_threshold_X = NULL,
                                         user_pval_threshold_Y = NULL) {
  
  cat("\n===== Adaptive Threshold Determination =====\n")
  
  if (!is.null(user_pval_threshold_X)) {
    thresh_X_strong <- user_pval_threshold_X
    cat(sprintf("Using user X threshold: %.2e\n", thresh_X_strong))
  } else {
    gwas_thresholds <- c(5e-8, 1e-5, 1e-4, 1e-3, 0.01, 0.05)
    n_below <- sapply(gwas_thresholds, function(t) sum(p_X < t))
    valid_thresholds <- gwas_thresholds[n_below >= 5]
    
    if (length(valid_thresholds) > 0) {
      thresh_X_strong <- valid_thresholds[1]
      cat(sprintf("Auto X threshold: %.2e (n=%d SNPs)\n", 
                  thresh_X_strong, sum(p_X < thresh_X_strong)))
    } else {
      thresh_X_strong <- quantile(p_X, 0.2)
      cat(sprintf("Using 20th percentile: %.2e\n", thresh_X_strong))
    }
  }
  
  if (!is.null(user_pval_threshold_Y)) {
    thresh_Y_sig <- user_pval_threshold_Y
    cat(sprintf("Using user Y threshold: %.2e\n", thresh_Y_sig))
  } else {
    thresh_Y_sig <- 0.05
    cat(sprintf("Using default Y threshold: %.2e\n", thresh_Y_sig))
  }
  
  thresh_weak <- 0.05
  
  return(list(
    thresh_X_strong = thresh_X_strong,
    thresh_Y_sig = thresh_Y_sig,
    thresh_weak = thresh_weak
  ))
}

################################################################################
# 智能Dirichlet先验（保持不变）
################################################################################

compute_smart_dirichlet_prior <- function(beta_X, beta_Y, se_X, se_Y, 
                                         p_X = NULL, p_Y = NULL,
                                         pval_threshold_X = NULL,
                                         pval_threshold_Y = NULL,
                                         prior_strength = 1.0,
                                         n_components = 3) {
  
  J <- length(beta_X)
  
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  if (is.null(p_Y)) p_Y <- 2 * pnorm(-abs(beta_Y / se_Y))
  
  cat(sprintf("\n===== Smart Dirichlet Prior (%d components) =====\n", n_components))
  
  # 1. 自适应阈值
  thresholds <- determine_adaptive_thresholds(p_X, p_Y, pval_threshold_X, pval_threshold_Y)
  thresh_X_strong <- thresholds$thresh_X_strong
  thresh_Y_sig <- thresholds$thresh_Y_sig
  thresh_weak <- thresholds$thresh_weak
  
  # 2. 四象限分类
  X_strong <- p_X < thresh_X_strong
  X_weak <- p_X > thresh_weak
  Y_sig <- p_Y < thresh_Y_sig
  Y_weak <- p_Y > thresh_weak
  
  n_quad1 <- sum(X_strong & Y_sig)
  n_quad2 <- sum(X_strong & Y_weak)
  n_quad3 <- sum(X_weak & Y_sig)
  n_quad4 <- sum(X_weak & Y_weak)
  
  cat(sprintf("\nQuadrant classification (J=%d):\n", J))
  cat(sprintf("  ① X-strong & Y-sig:  %3d (%.1f%%)\n", n_quad1, 100*n_quad1/J))
  cat(sprintf("  ② X-strong & Y-weak: %3d (%.1f%%)\n", n_quad2, 100*n_quad2/J))
  cat(sprintf("  ③ X-weak & Y-sig:    %3d (%.1f%%)\n", n_quad3, 100*n_quad3/J))
  cat(sprintf("  ④ X-weak & Y-weak:   %3d (%.1f%%)\n", n_quad4, 100*n_quad4/J))
  
  # 3. 多效性检测
  X_strong_idx <- which(X_strong)
  pleiotropy_detected <- FALSE
  ratio_est <- 0
  
  if (length(X_strong_idx) >= 5) {
    valid_idx <- X_strong_idx[is.finite(beta_X[X_strong_idx]) & 
                              is.finite(beta_Y[X_strong_idx]) &
                              abs(beta_X[X_strong_idx]) > 1e-10]
    
    if (length(valid_idx) >= 5) {
      weights <- 1 / (se_Y[valid_idx]^2)
      ratio_est <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / 
                   sum(weights * beta_X[valid_idx]^2)
      
      X_mat <- cbind(1, beta_X[valid_idx])
      W <- diag(weights)
      tryCatch({
        coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[valid_idx]
        residuals <- beta_Y[valid_idx] - X_mat %*% coef_egger
        mse <- sum(weights * residuals^2) / (length(valid_idx) - 2)
        var_coef <- mse * solve(t(X_mat) %*% W %*% X_mat)
        se_intercept <- sqrt(var_coef[1, 1])
        z_intercept <- abs(coef_egger[1] / se_intercept)
        
        pleiotropy_detected <- (z_intercept > 1.96)
        
        cat(sprintf("\nMR estimates (n=%d IVs):\n", length(valid_idx)))
        cat(sprintf("  IVW ratio: %.4f\n", ratio_est))
        cat(sprintf("  Egger intercept: %.4f (Z=%.2f)\n", coef_egger[1], z_intercept))
        cat(sprintf("  Pleiotropy: %s\n", ifelse(pleiotropy_detected, "Detected", "Not detected")))
      }, error = function(e) {
        cat(sprintf("\nIVW ratio: %.4f\n", ratio_est))
      })
    }
  }
  
  # 4. 根据成分数构建Dirichlet先验
  if (n_components == 3) {
    # 3成分：Valid, Valid+UHP, NULL/UHP only
    alpha_pi <- rep(1, 3)
    comp_names <- c("Valid", "Valid+UHP", "NULL/UHP")
    
    cat(sprintf("\nDirichlet heuristics (3-comp: %s):\n", 
                paste(comp_names, collapse=", ")))
    
    # 规则1：Null组件
    prop_null <- n_quad4 / J
    if (prop_null > 0.2) {
      alpha_pi[3] <- alpha_pi[3] + 3 * (prop_null / 0.2)
      cat(sprintf("  [1] Null %.1f%% → α[NULL/UHP] += %.2f\n",
                  100*prop_null, 3*(prop_null/0.2)))
    }
    
    # 规则2：弱X强Y → UHP
    prop_uhp <- n_quad3 / J
    if (prop_uhp > 0.05) {
      alpha_pi[3] <- alpha_pi[3] + 2 * (prop_uhp / 0.05)
      cat(sprintf("  [2] Weak-X strong-Y %.1f%% → α[NULL/UHP] += %.2f\n",
                  100*prop_uhp, 2*(prop_uhp/0.05)))
    }
    
    # 规则3：X强Y强 - 可能包含UHP
    prop_ambiguous <- n_quad1 / J
    if (prop_ambiguous > 0.1) {
      if (pleiotropy_detected) {
        alpha_pi[2] <- alpha_pi[2] + 3 * (prop_ambiguous / 0.1)
        cat(sprintf("  [3] X-strong Y-strong %.1f%% with pleiotropy → α[Valid+UHP] += %.2f\n",
                    100*prop_ambiguous, 3*(prop_ambiguous/0.1)))
      } else {
        alpha_pi[1] <- alpha_pi[1] + 2 * (prop_ambiguous / 0.1)
        alpha_pi[2] <- alpha_pi[2] + 1 * (prop_ambiguous / 0.1)
        cat(sprintf("  [3] X-strong Y-strong %.1f%% no pleiotropy → α[Valid] += 2, α[Valid+UHP] += 1\n",
                    100*prop_ambiguous))
      }
    }
    
    # 规则4：X强Y弱 - 清洁有效工具变量
    prop_valid_clean <- n_quad2 / J
    if (prop_valid_clean > 0.1) {
      alpha_pi[1] <- alpha_pi[1] + 4 * (prop_valid_clean / 0.1)
      cat(sprintf("  [4] X-strong Y-weak %.1f%% → α[Valid] += %.2f\n",
                  100*prop_valid_clean, 4*(prop_valid_clean/0.1)))
    }
    
  } else if (n_components == 4) {
    # 4成分：Valid, Valid+UHP, Valid+UHP+CHP, NULL
    alpha_pi <- rep(1, 4)
    comp_names <- c("Valid", "Valid+UHP", "Valid+UHP+CHP", "NULL")
    
    cat(sprintf("\nDirichlet heuristics (4-comp: %s):\n", 
                paste(comp_names, collapse=", ")))
    
    # 规则1：Null组件
    prop_null <- n_quad4 / J
    if (prop_null > 0.2) {
      alpha_pi[4] <- alpha_pi[4] + 3 * (prop_null / 0.2)
      cat(sprintf("  [1] Null %.1f%% → α[NULL] += %.2f\n",
                  100*prop_null, 3*(prop_null/0.2)))
    }
    
    # 规则2：弱X强Y
    prop_uhp <- n_quad3 / J
    if (prop_uhp > 0.05) {
      if (pleiotropy_detected) {
        alpha_pi[2] <- alpha_pi[2] + 2 * (prop_uhp / 0.05)
        cat(sprintf("  [2] Weak-X strong-Y %.1f%% with pleiotropy → α[Valid+UHP] += %.2f\n",
                    100*prop_uhp, 2*(prop_uhp/0.05)))
      } else {
        alpha_pi[3] <- alpha_pi[3] + 2 * (prop_uhp / 0.05)
        cat(sprintf("  [2] Weak-X strong-Y %.1f%% no pleiotropy → α[UHP+CHP] += %.2f\n",
                    100*prop_uhp, 2*(prop_uhp/0.05)))
      }
    }
    
    # 规则3：X强Y弱（清洁有效工具变量）
    prop_valid_clean <- n_quad2 / J
    if (prop_valid_clean > 0.1) {
      alpha_pi[1] <- alpha_pi[1] + 5 * (prop_valid_clean / 0.1)
      cat(sprintf("  [3] Clean Valid IVs %.1f%% → α[Valid] += %.2f\n",
                  100*prop_valid_clean, 5*(prop_valid_clean/0.1)))
    }
    
    # 规则4：X强Y强
    prop_ambiguous <- n_quad1 / J
    if (prop_ambiguous > 0.1) {
      if (pleiotropy_detected) {
        alpha_pi[2] <- alpha_pi[2] + 3 * (prop_ambiguous / 0.1)
        cat(sprintf("  [4] X-strong Y-strong %.1f%% with pleiotropy → α[Valid+UHP] += %.2f\n",
                    100*prop_ambiguous, 3*(prop_ambiguous/0.1)))
      } else {
        alpha_pi[1] <- alpha_pi[1] + 3 * (prop_ambiguous / 0.1)
        alpha_pi[3] <- alpha_pi[3] + 3 * (prop_ambiguous / 0.1)
        cat(sprintf("  [4] X-strong Y-strong %.1f%% no pleiotropy → α[Valid] and α[UHP+CHP] += 3\n",
                    100*prop_ambiguous))
      }
    }
    
    # 规则5：Y相对更弱
    p_ratio <- median(p_Y) / median(p_X)
    if (p_ratio > 10 && n_quad2 > n_quad1) {
      alpha_pi[1] <- alpha_pi[1] + 2
      cat(sprintf("  [5] Y much weaker (ratio=%.1f) → α[Valid] += 2\n", p_ratio))
    }
    
    # 规则6：Y相对更强
    if (p_ratio < 0.5 && n_quad3 > 0.1 * J) {
      alpha_pi[3] <- alpha_pi[3] + 2
      cat(sprintf("  [6] Y stronger (ratio=%.2f) + weak-X strong-Y → α[UHP+CHP] += 2\n",
                  p_ratio))
    }
  }
  
  # 样本量调整（所有模型通用）
  if (J < 50) {
    alpha_pi <- alpha_pi * 2
    cat(sprintf("  [*] Small sample (J=%d) → all α × 2\n", J))
  } else if (J > 500) {
    alpha_pi <- alpha_pi * 0.5
    cat(sprintf("  [*] Large sample (J=%d) → all α × 0.5\n", J))
  }
  
  alpha_pi <- alpha_pi * prior_strength
  if (prior_strength != 1.0) {
    cat(sprintf("  [*] User strength: × %.2f\n", prior_strength))
  }
  
  alpha_pi <- pmax(alpha_pi, 0.5)
  
  cat(sprintf("\nFinal alpha_pi:\n"))
  for (i in 1:n_components) {
    cat(sprintf("  Component %d [%15s]: α=%.2f → E[π]=%.3f\n",
                i, comp_names[i], alpha_pi[i], alpha_pi[i]/sum(alpha_pi)))
  }
  
  prior_concentration <- sum(alpha_pi)
  cat(sprintf("\nPrior concentration: %.2f ", prior_concentration))
  if (prior_concentration < 8) {
    cat("(weak)\n")
  } else if (prior_concentration < 20) {
    cat("(moderate)\n")
  } else {
    cat("(strong)\n")
  }
  
  return(list(
    alpha_pi = alpha_pi,
    thresholds = thresholds,
    classification = list(
      n_quad1 = n_quad1, n_quad2 = n_quad2,
      n_quad3 = n_quad3, n_quad4 = n_quad4
    ),
    p_ratio = if (exists("p_ratio")) p_ratio else median(p_Y) / median(p_X),
    ratio_est = ratio_est,
    pleiotropy_detected = pleiotropy_detected,
    prior_concentration = prior_concentration
  ))
}

################################################################################
# 其他先验（保持不变）
################################################################################

compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL, n_components = 3) {
  J <- length(beta_X)
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  
  thresholds <- determine_adaptive_thresholds(p_X, 2*pnorm(-abs(beta_Y/se_Y)))
  S_liberal <- which(p_X < thresholds$thresh_X_strong)
  
  if (length(S_liberal) >= 5) {
    gamma_max <- max(abs(beta_Y[S_liberal] / beta_X[S_liberal]), na.rm = TRUE)
    sigma_theta_c <- min(gamma_max / 1.96, 2)
  } else {
    sigma_theta_c <- 1
  }
  
  S_strong <- S_liberal
  if (length(S_strong) >= 3) {
    sigma_x_sq_hat <- max(var(beta_X[S_strong]) - mean(se_X[S_strong]^2), 1e-6)
    a_x <- 3; b_x <- 2 * sigma_x_sq_hat
  } else {
    a_x <- 2; b_x <- 0.1
  }
  
  if (length(S_strong) >= 3) {
    weights <- 1 / se_Y[S_strong]^2
    X_mat <- cbind(1, beta_X[S_strong])
    W <- diag(weights)
    tryCatch({
      coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[S_strong]
      residuals <- beta_Y[S_strong] - X_mat %*% coef_egger
      mse <- sum(weights * residuals^2) / (length(S_strong) - 2)
      var_coef <- mse * solve(t(X_mat) %*% W %*% X_mat)
      se_intercept <- sqrt(var_coef[1, 1])
      z_intercept <- abs(coef_egger[1] / se_intercept)
      if (z_intercept >= 1.96) {
        sigma_y_hat <- se_intercept * sqrt(sum(weights * beta_X[S_strong]^2))
        a_y <- 2.5; b_y <- 1.5 * sigma_y_hat^2
      } else {
        a_y <- 2; b_y <- 0.1
      }
    }, error = function(e) {
      a_y <<- 2; b_y <<- 0.1
    })
  } else {
    a_y <- 2; b_y <- 0.1
  }
  
  # 对于4成分模型，需要额外的CHP参数
  if (n_components == 4) {
    if (length(S_strong) >= 3) {
      ratios <- beta_Y[S_strong] / beta_X[S_strong]
      if (all(is.finite(ratios))) {
        ratio_sd <- sd(ratios, na.rm = TRUE)
        ivw_estimate <- median(ratios, na.rm = TRUE)
        chp_candidates <- which(abs(ratios - ivw_estimate) > 2 * ratio_sd)
        
        if (length(chp_candidates) >= 3) {
          beta2_est <- median(ratios[chp_candidates], na.rm = TRUE)
          residuals <- beta_Y[S_strong[chp_candidates]] - beta2_est * beta_X[S_strong[chp_candidates]]
          sigma_tilde_c_sq_hat <- max(mean(residuals^2) - mean(se_Y[S_strong[chp_candidates]]^2), 1e-6)
          a_tilde_c <- 2.5
          b_tilde_c <- 1.5 * sigma_tilde_c_sq_hat
        } else {
          a_tilde_c <- 2; b_tilde_c <- 0.05
        }
      } else {
        a_tilde_c <- 2; b_tilde_c <- 0.05
      }
    } else {
      a_tilde_c <- 2; b_tilde_c <- 0.05
    }
    
    return(list(
      sigma_theta_c = sigma_theta_c,
      a_x = a_x, b_x = b_x,
      a_y = a_y, b_y = b_y,
      a_tilde_c = a_tilde_c, b_tilde_c = b_tilde_c
    ))
  } else {
    # 3成分模型不需要CHP参数
    return(list(
      sigma_theta_c = sigma_theta_c,
      a_x = a_x, b_x = b_x,
      a_y = a_y, b_y = b_y
    ))
  }
}

################################################################################
# 收敛性诊断（适配cmdstanr）
################################################################################

check_convergence <- function(fit, n_chains = 4, iter = 1000, warmup = 200, n_components = 3) {
  cat("\n===== Convergence Diagnostics =====\n")
  
  # 使用cmdstanr的summary方法
  summary_fit <- fit$summary()
  
  if (n_components == 3) {
    key_params <- c("theta", "sigma_x_sq", "sigma_y_sq",
                    paste0("pi[", 1:n_components, "]"))
  } else {
    key_params <- c("theta", "beta2", "sigma_x_sq", "sigma_y_sq", "sigma_tilde_c_sq",
                    paste0("pi[", 1:n_components, "]"))
  }
  
  summary_subset <- summary_fit[summary_fit$variable %in% key_params, ]
  
  rhat_vals <- summary_subset$rhat
  names(rhat_vals) <- summary_subset$variable
  n_eff_vals <- summary_subset$ess_bulk
  names(n_eff_vals) <- summary_subset$variable
  
  issues <- character(0)
  
  if (any(is.na(rhat_vals))) {
    issues <- c(issues, "Rhat contains NA")
  }
  if (any(rhat_vals > 1.1, na.rm = TRUE)) {
    bad_params <- names(which(rhat_vals > 1.1))
    issues <- c(issues, sprintf("Rhat > 1.1: %s", paste(bad_params, collapse=", ")))
  }
  
  if (any(n_eff_vals < 100, na.rm = TRUE)) {
    bad_params <- names(which(n_eff_vals < 100))
    issues <- c(issues, sprintf("ESS < 100: %s", paste(bad_params, collapse=", ")))
  }
  
  n_total <- (iter - warmup) * n_chains
  ess_ratios <- n_eff_vals / n_total
  min_ess_ratio <- min(ess_ratios, na.rm = TRUE)
  
  if (any(ess_ratios < 0.1, na.rm = TRUE)) {
    bad_params <- names(which(ess_ratios < 0.1))
    issues <- c(issues, sprintf("ESS/Total < 0.1: %s", paste(bad_params, collapse=", ")))
  }
  
  # 检查divergences
  divergences <- fit$diagnostic_summary()$num_divergent
  total_divergences <- sum(divergences)
  
  if (total_divergences > 0) {
    issues <- c(issues, sprintf("%d divergent transitions", total_divergences))
  }
  
  # 检查tree depth
  max_treedepth <- fit$diagnostic_summary()$num_max_treedepth
  if (sum(max_treedepth) > 0) {
    issues <- c(issues, "Maximum tree depth reached")
  }
  
  converged <- length(issues) == 0
  
  cat(sprintf("\nParameter diagnostics:\n"))
  cat(sprintf("  Rhat range: [%.4f, %.4f]\n",
              min(rhat_vals, na.rm = TRUE), max(rhat_vals, na.rm = TRUE)))
  cat(sprintf("  ESS range: [%.0f, %.0f]\n",
              min(n_eff_vals, na.rm = TRUE), max(n_eff_vals, na.rm = TRUE)))
  cat(sprintf("  Min ESS ratio: %.3f\n", min_ess_ratio))
  
  cat(sprintf("\nSampler diagnostics:\n"))
  cat(sprintf("  Divergent transitions: %d\n", total_divergences))
  cat(sprintf("  Max tree depth warnings: %d\n", sum(max_treedepth)))
  
  if (!converged) {
    cat("\n[WARNING] Convergence issues detected:\n")
    for (issue in issues) {
      cat(sprintf("  - %s\n", issue))
    }
  } else {
    cat("\n[OK] All diagnostics passed\n")
  }
  
  return(list(
    converged = converged,
    issues = issues,
    divergences = total_divergences,
    min_ess_ratio = min_ess_ratio,
    max_treedepth = sum(max_treedepth)
  ))
}

################################################################################
# 初始值设置（保持不变）
################################################################################

get_initial_values <- function(beta_X, beta_Y, se_X, se_Y, priors, n_chains = 4, n_components = 3) {
  
  valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & se_X > 0 & se_Y > 0
  
  if (sum(valid_idx) >= 5) {
    weights <- 1 / (se_Y[valid_idx]^2)
    theta_ivw <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) /
                 sum(weights * beta_X[valid_idx]^2)
    if (!is.finite(theta_ivw)) theta_ivw <- 0
    else theta_ivw <- max(min(theta_ivw, 2), -2)
  } else {
    theta_ivw <- 0
  }
  
  theta_egger <- theta_ivw
  if (sum(valid_idx) >= 10) {
    tryCatch({
      X_mat <- cbind(1, beta_X[valid_idx])
      W <- diag(weights)
      coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[valid_idx]
      theta_egger <- coef_egger[2]
      if (!is.finite(theta_egger) || abs(theta_egger) > 5) {
        theta_egger <- theta_ivw
      }
    }, error = function(e) {
      theta_egger <<- theta_ivw
    })
  }
  
  init_list <- lapply(1:n_chains, function(chain_id) {
    theta_init <- theta_egger + rnorm(1, 0, 0.15)
    theta_init <- max(min(theta_init, 3), -3)
    
    if (n_components == 3) {
      list(
        theta_raw = theta_init / priors$sigma_theta_c,
        sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
        sigma_y_sq = abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2)),
        pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi))
      )
    } else {
      beta2_init <- theta_ivw + rnorm(1, 0, 0.3)
      beta2_init <- max(min(beta2_init, 3), -3)
      
      list(
        theta_raw = theta_init / priors$sigma_theta_c,
        beta2_raw = beta2_init / priors$sigma_theta_c,
        sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
        sigma_y_sq = abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2)),
        sigma_tilde_c_sq = abs(priors$b_tilde_c / priors$a_tilde_c * rlnorm(1, 0, 0.3)),
        pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi))
      )
    }
  })
  
  return(init_list)
}

################################################################################
# 单模型拟合函数（cmdstanr版本）
################################################################################

fit_single_model <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0,
                             p_X = NULL, p_Y = NULL,
                             pval_threshold_X = NULL,
                             pval_threshold_Y = NULL,
                             prior_strength = 1.0,
                             n_components = 3,
                             compiled_model = NULL,
                             n_chains = 4, iter = 1000, warmup = 200) {
  
  cat(sprintf("\n========================================\n"))
  cat(sprintf("Fitting %d-component model\n", n_components))
  cat(sprintf("========================================\n"))
  
  J <- length(beta_X)
  
  # 计算先验
  dirichlet_info <- compute_smart_dirichlet_prior(
    beta_X, beta_Y, se_X, se_Y, p_X, p_Y,
    pval_threshold_X, pval_threshold_Y, prior_strength,
    n_components = n_components
  )
  
  other_priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X, n_components)
  priors <- c(other_priors, list(alpha_pi = dirichlet_info$alpha_pi))
  
  cat(sprintf("\n  sigma(theta) = %.4f\n", priors$sigma_theta_c))
  cat(sprintf("  E[sigma^2_x] = %.6f\n", priors$b_x / priors$a_x))
  cat(sprintf("  E[sigma^2_y] = %.6f\n", priors$b_y / priors$a_y))
  if (n_components == 4) {
    cat(sprintf("  E[sigma^2_tilde_c] = %.6f\n", priors$b_tilde_c / priors$a_tilde_c))
  }
  
  # 准备Stan数据
  stan_data <- list(
    J = J, beta_X_hat = beta_X, beta_Y_hat = beta_Y,
    se_X = se_X, se_Y = se_Y, rho_e = rho_e,
    sigma_theta_c = priors$sigma_theta_c,
    a_x = priors$a_x, b_x = priors$b_x,
    a_y = priors$a_y, b_y = priors$b_y,
    alpha_pi = priors$alpha_pi
  )
  
  # 对于4成分模型，添加额外的参数
  if (n_components == 4) {
    stan_data$a_tilde_c <- priors$a_tilde_c
    stan_data$b_tilde_c <- priors$b_tilde_c
  }
  
  # 初始值
  init_values <- get_initial_values(beta_X, beta_Y, se_X, se_Y, priors, n_chains, n_components)
  
  # 拟合模型（使用cmdstanr）
  cat(sprintf("\nFitting Stan model with cmdstanr...\n"))
  fit <- compiled_model$sample(
    data = stan_data,
    init = init_values,
    chains = n_chains,
    parallel_chains = min(n_chains, parallel::detectCores()),
    iter_warmup = warmup,
    iter_sampling = iter - warmup,
    # adapt_delta = 0.95,
    # max_treedepth = 12,
    # step_size = 0.1,
    refresh = 0,
    show_messages = FALSE
  )
  
  # 收敛诊断
  conv_result <- check_convergence(fit, n_chains, iter, warmup, n_components)
  
  # 提取结果（使用cmdstanr的draws方法）
  draws <- fit$draws(format = "df")
  
  theta_samples <- draws$theta
  theta_mean <- mean(theta_samples)
  theta_se <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  
  z_wald <- theta_mean / theta_se
  p_wald <- 2 * pnorm(-abs(z_wald))
  
  # 提取pi
  pi_cols <- paste0("pi[", 1:n_components, "]")
  pi_samples <- suppressWarnings(as.matrix((draws[, pi_cols])))
  pi_mean <- colMeans(pi_samples)
  pi_sd <- apply(pi_samples, 2, sd)
  
  # 对于4成分模型，提取额外的参数
  if (n_components == 4) {
    beta2_samples <- draws$beta2
    delta_samples <- draws$delta
    
    beta2_mean <- mean(beta2_samples)
    beta2_ci <- quantile(beta2_samples, c(0.025, 0.975))
    
    delta_mean <- mean(delta_samples)
    delta_ci <- quantile(delta_samples, c(0.025, 0.975))
  } else {
    beta2_samples <- NULL
    delta_samples <- NULL
    beta2_mean <- NA
    beta2_ci <- c(NA, NA)
    delta_mean <- NA
    delta_ci <- c(NA, NA)
  }
  
  # 计算LOO（使用稳健方法自动处理高Pareto k）
  log_lik_cols <- paste0("log_lik[", 1:J, "]")
  # 使用suppressWarnings消除良性警告
  log_lik_matrix <- suppressWarnings(as.matrix(draws[, log_lik_cols]))
  loo_result <- compute_robust_loo(fit, log_lik_matrix)
  
  cat(sprintf("\n%d-component model fitted successfully\n", n_components))
  cat(sprintf("  theta = %.4f (95%% CI: [%.4f, %.4f])\n", theta_mean, theta_ci[1], theta_ci[2]))
  
  result <- list(
    fit = fit,
    priors = priors,
    dirichlet_info = dirichlet_info,
    convergence = conv_result,
    n_components = n_components,
    pi_posterior = list(mean = pi_mean, sd = pi_sd),
    theta = list(
      mean = theta_mean,
      se = theta_se,
      ci = theta_ci,
      z = z_wald,
      p_value = p_wald,
      samples = theta_samples
    ),
    loo_result = loo_result
  )
  
  # 对于4成分模型，添加额外的结果
  if (n_components == 4) {
    result$beta2 <- list(
      mean = beta2_mean,
      ci = beta2_ci,
      samples = beta2_samples
    )
    result$delta <- list(
      mean = delta_mean,
      ci = delta_ci,
      samples = delta_samples
    )
  }
  
  return(result)
}

################################################################################
# 模型比较函数（保持不变）
################################################################################

compare_models_elpd <- function(result_3comp, result_4comp,
                               significance_level = 0.05) {
  
  cat("\n\n")
  cat("================================================================================\n")
  cat("                          MODEL COMPARISON VIA ELPD                            \n")
  cat("================================================================================\n\n")
  
  # 提取LOO结果
  loo_3 <- result_3comp$loo_result
  loo_4 <- result_4comp$loo_result
  
  # 使用loo_compare进行比较
  comp <- loo_compare(list(
    "3-comp" = loo_3,
    "4-comp" = loo_4
  ))
  
  cat("LOO comparison table:\n")
  cat("(Models ranked by ELPD, best model first)\n\n")
  print(comp)
  
  # 提取结果
  best_model_name <- rownames(comp)[1]
  
  cat("\n\n")
  cat("================================================================================\n")
  cat("                        PAIRWISE SIGNIFICANCE TESTS                            \n")
  cat("================================================================================\n\n")
  cat("Using one-sided normal test: Z = ΔELPD / SE(ΔELPD)\n")
  cat(sprintf("Significance level: α = %.3f (Z_crit = %.3f)\n\n",
              significance_level, qnorm(1 - significance_level)))
  
  # 进行成对比较
  comparisons <- list()
  
  for (i in 2:nrow(comp)) {
    model_i <- rownames(comp)[i]
    elpd_diff <- comp[i, "elpd_diff"]
    se_diff <- comp[i, "se_diff"]
    
    # 计算Z统计量（单尾检验）
    z_stat <- abs(elpd_diff) / se_diff
    p_value_one_sided <- pnorm(-z_stat)  # 单尾
    
    is_significant <- (z_stat > qnorm(1 - significance_level))
    
    cat(sprintf("Compare: %s vs %s\n", best_model_name, model_i))
    cat(sprintf("  ΔELPD = %.2f (SE = %.2f)\n", elpd_diff, se_diff))
    cat(sprintf("  Z = %.3f, one-sided p = %.4f %s\n",
                z_stat, p_value_one_sided,
                ifelse(is_significant, "***", "")))
    cat(sprintf("  Conclusion: %s\n\n",
                ifelse(is_significant,
                      sprintf("%s is significantly better", best_model_name),
                      "No significant difference")))
    
    comparisons[[model_i]] <- list(
      elpd_diff = elpd_diff,
      se_diff = se_diff,
      z_stat = z_stat,
      p_value = p_value_one_sided,
      is_significant = is_significant
    )
  }
  
  cat("================================================================================\n")
  cat("                            MODEL SELECTION                                    \n")
  cat("================================================================================\n\n")
  
  # 模型选择逻辑
  if (best_model_name == "3-comp") {
    selected_model <- "3-comp"
    selected_result <- result_3comp
    cat("Selected model: 3-component\n")
    cat("Reason: Simpler model with best ELPD\n")
    
  } else if (best_model_name == "4-comp") {
    # 检查4-comp是否显著优于3-comp
    if (comparisons[["3-comp"]]$is_significant) {
      selected_model <- "4-comp"
      selected_result <- result_4comp
      cat("Selected model: 4-component\n")
      cat("Reason: Significantly better than 3-component model\n")
    } else {
      selected_model <- "3-comp"
      selected_result <- result_3comp
      cat("Selected model: 3-component (Occam's razor)\n")
      cat("Reason: No significant improvement from 4-component, prefer simpler model\n")
    }
  }
  
  cat("\n")
  cat("================================================================================\n")
  cat("                         FINAL INFERENCE RESULTS                               \n")
  cat("================================================================================\n\n")
  
  cat(sprintf("Based on %s:\n\n", selected_model))
  cat(sprintf("Causal effect (theta):\n"))
  cat(sprintf("  Estimate: %.4f (SE = %.4f)\n",
              selected_result$theta$mean, selected_result$theta$se))
  cat(sprintf("  95%% CI: [%.4f, %.4f]\n",
              selected_result$theta$ci[1], selected_result$theta$ci[2]))
  cat(sprintf("  P-value: %.4e %s\n",
              selected_result$theta$p_value,
              ifelse(selected_result$theta$p_value < 0.05, "***", "")))
  
  if (selected_model == "4-comp") {
    cat(sprintf("\nConfounding bias (delta = beta2 - theta):\n"))
    cat(sprintf("  Estimate: %.4f\n", selected_result$delta$mean))
    cat(sprintf("  95%% CI: [%.4f, %.4f]\n",
                selected_result$delta$ci[1], selected_result$delta$ci[2]))
    
    if (selected_result$delta$ci[1] > 0) {
      cat("  Interpretation: Significant POSITIVE confounding bias\n")
    } else if (selected_result$delta$ci[2] < 0) {
      cat("  Interpretation: Significant NEGATIVE confounding bias\n")
    } else {
      cat("  Interpretation: No significant confounding bias\n")
    }
  }
  
  cat(sprintf("\nComponent weights (posterior mean):\n"))
  n_comp <- selected_result$n_components
  if (n_comp == 3) {
    comp_labels <- c("Valid", "Valid+UHP", "NULL/UHP")
  } else {
    comp_labels <- c("Valid", "Valid+UHP", "Valid+UHP+CHP", "NULL")
  }
  
  for (i in 1:n_comp) {
    cat(sprintf("  π[%d] (%15s): %.3f (SD = %.3f)\n",
                i, comp_labels[i],
                selected_result$pi_posterior$mean[i],
                selected_result$pi_posterior$sd[i]))
  }
  
  cat("\n")
  cat("================================================================================\n\n")
  
  return(list(
    comparison_table = comp,
    pairwise_tests = comparisons,
    selected_model = selected_model,
    selected_result = selected_result,
    best_elpd_model = best_model_name
  ))
}

################################################################################
# 主分析函数（比较所有模型 - cmdstanr并行优化版）
################################################################################
run_mr_model_comparison <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0,
                                   p_X = NULL, p_Y = NULL,
                                   pval_threshold_X = NULL,
                                   pval_threshold_Y = NULL,
                                   prior_strength = 1.0,
                                   n_chains = 4, iter = 1000, warmup = 200,
                                   significance_level = 0.05,
                                   use_parallel = TRUE,
                                   compiled_models = NULL) {
  
  cat("\n")
  cat("################################################################################\n")
  cat("#         MR MODEL COMPARISON: 3 vs 4 COMPONENTS (CMDSTANR PARALLEL)          #\n")
  cat("################################################################################\n\n")
  
  J <- length(beta_X)
  stopifnot("Need at least 10 SNPs" = J >= 10)
  stopifnot("All se must be positive" = all(se_X > 0) && all(se_Y > 0))
  stopifnot("rho_e must be in [-1, 1]" = abs(rho_e) <= 1)
  
  cat(sprintf("Analysis configuration:\n"))
  cat(sprintf("  Number of SNPs: %d\n", J))
  cat(sprintf("  Sample overlap: ρ = %.3f\n", rho_e))
  cat(sprintf("  MCMC: %d chains, %d iterations (%d warmup)\n", n_chains, iter, warmup))
  
  # 编译模型（如果尚未编译）
  if (is.null(compiled_models)) {
    cat("\nCompiling Stan models...\n")
    compiled_models <- compile_stan_models()
  } else {
    cat("\nUsing pre-compiled Stan models\n")
  }
  
  # ========== 并行配置 ==========
  total_cores <- parallel::detectCores()
  cat(sprintf("  Available cores: %d\n", total_cores))
  
  if (use_parallel && total_cores >= 4) {
    # 启用并行
    if (.Platform$OS.type == "windows") {
      plan(multisession, workers = 2)
      cat("  Parallel mode: ENABLED (multisession)\n")
    } else {
      plan(multicore, workers = 2)
      cat("  Parallel mode: ENABLED (multicore)\n")
    }
    
    # 调整每个模型的链数以利用所有核心
    if (total_cores >= 8) {
      chains_per_model <- n_chains
    } else if (total_cores >= 4) {
      chains_per_model <- max(2, floor(total_cores / 2))
    } else {
      chains_per_model <- 2
    }
    
    if (chains_per_model != n_chains) {
      cat(sprintf("  Adjusted chains: %d -> %d per model\n", n_chains, chains_per_model))
    }
    
  } else {
    plan(sequential)
    chains_per_model <- n_chains
    cat("  Parallel mode: DISABLED (sequential)\n")
  }
  
  cat(sprintf("  Significance level: α = %.3f\n\n", significance_level))
  
  # ========== 并行拟合模型 ==========
  cat("===== Fitting Models =====\n")
  start_time <- Sys.time()
  
  if (use_parallel && !inherits(plan(), "sequential")) {
    cat("Running 3-comp and 4-comp models in PARALLEL...\n\n")
    
    # 使用future_lapply并行运行
    results_list <- future_lapply(
      X = c(3, 4),
      FUN = function(n_comp) {
        compiled_model <- if (n_comp == 3) {
          compiled_models$model_3comp
        } else {
          compiled_models$model_4comp
        }
        
        fit_single_model(
          beta_X = beta_X,
          beta_Y = beta_Y,
          se_X = se_X,
          se_Y = se_Y,
          rho_e = rho_e,
          p_X = p_X,
          p_Y = p_Y,
          pval_threshold_X = pval_threshold_X,
          pval_threshold_Y = pval_threshold_Y,
          prior_strength = prior_strength,
          n_components = n_comp,
          compiled_model = compiled_model,
          n_chains = chains_per_model,
          iter = iter,
          warmup = warmup
        )
      },
      future.seed = TRUE
    )
    
    result_3comp <- results_list[[1]]
    result_4comp <- results_list[[2]]
    
  } else {
    cat("Running models SEQUENTIALLY...\n\n")
    
    # 串行运行
    result_3comp <- fit_single_model(
      beta_X, beta_Y, se_X, se_Y, rho_e,
      p_X, p_Y, pval_threshold_X, pval_threshold_Y,
      prior_strength, n_components = 3,
      compiled_model = compiled_models$model_3comp,
      chains_per_model, iter, warmup
    )
    
    result_4comp <- fit_single_model(
      beta_X, beta_Y, se_X, se_Y, rho_e,
      p_X, p_Y, pval_threshold_X, pval_threshold_Y,
      prior_strength, n_components = 4,
      compiled_model = compiled_models$model_4comp,
      chains_per_model, iter, warmup
    )
  }
  
  elapsed_time <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
  
  cat("\n===== Model Fitting Complete =====\n")
  cat(sprintf("Total elapsed time: %.2f minutes\n", elapsed_time))
  
  # 重置为sequential
  plan(sequential)
  
  # ========== 模型比较 ==========
  comparison_results <- compare_models_elpd(
    result_3comp, result_4comp,
    significance_level
  )
  
  return(list(
    result_3comp = result_3comp,
    result_4comp = result_4comp,
    comparison = comparison_results,
    selected_model = comparison_results$selected_model,
    final_result = comparison_results$selected_result,
    elapsed_time_minutes = elapsed_time,
    parallel_used = use_parallel && (total_cores >= 4),
    compiled_models = compiled_models
  ))
}

################################################################################
# 绘图函数（保持不变）
################################################################################

plot_model_comparison <- function(comparison_results) {
  
  comp_table <- comparison_results$comparison_table
  
  # 提取数据
  models <- rownames(comp_table)
  elpd <- comp_table[, "elpd_diff"] + comp_table[1, "elpd_loo"]
  se <- comp_table[, "se_diff"]
  
  # 对于第一个模型，使用原始SE
  se[1] <- comparison_results$selected_result$loo_result$estimates["elpd_loo", "SE"]
  
  par(mfrow = c(1, 1), mar = c(5, 5, 4, 2))
  
  x_pos <- 1:length(models)
  plot(x_pos, elpd, ylim = range(c(elpd - 2*se, elpd + 2*se)),
       xlab = "", ylab = "ELPD", xaxt = "n",
       main = "Model Comparison via LOO-CV",
       pch = 19, cex = 1.5, col = "steelblue")
  
  arrows(x_pos, elpd - se, x_pos, elpd + se,
         angle = 90, code = 3, length = 0.1, col = "steelblue", lwd = 2)
  
  axis(1, at = x_pos, labels = models, las = 1)
  
  abline(h = elpd[1], lty = 2, col = "red")
  
  best_model <- comparison_results$selected_model
  legend("bottomright",
         legend = c("Best model", sprintf("Selected: %s", best_model)),
         col = c("red", "black"), lty = c(2, NA), pch = c(NA, NA),
         bty = "n", cex = 0.9)
  
  grid()
}

plot_theta_comparison <- function(result_3comp, result_4comp) {
  
  par(mfrow = c(1, 2), mar = c(4, 4, 3, 1))
  
  # 3-comp
  hist(result_3comp$theta$samples, breaks = 50, col = "lightblue", border = "white",
       main = "3-component", xlab = "theta", freq = FALSE, xlim = range(c(
         result_3comp$theta$samples,
         result_4comp$theta$samples
       )))
  abline(v = result_3comp$theta$mean, col = "red", lwd = 2)
  abline(v = 0, col = "black", lty = 2)
  
  # 4-comp
  hist(result_4comp$theta$samples, breaks = 50, col = "lightgreen", border = "white",
       main = "4-component", xlab = "theta", freq = FALSE, xlim = range(c(
         result_3comp$theta$samples,
         result_4comp$theta$samples
       )))
  abline(v = result_4comp$theta$mean, col = "red", lwd = 2)
  abline(v = 0, col = "black", lty = 2)
  
  par(mfrow = c(1, 1))
}

################################################################################
# 模拟数据（保持不变）
################################################################################
simulate_mr_data <- function(J = 200, theta_true = 0, delta_true = 0.2,
                             prop_valid = 0.3, prop_valid_uhp = 0.1, 
                             prop_chp = 0.2, prop_chp_uhp = 0.1,
                             prop_uhp = 0.1, prop_null = 0.2) {
  
  props <- c(prop_valid, prop_valid_uhp, prop_chp, prop_chp_uhp, prop_uhp, prop_null)
  props <- props / sum(props)
  
  components <- sample(1:6, J, replace = TRUE, prob = props)
  
  beta2_true <- theta_true + delta_true
  
  u_x <- rnorm(J, 0, 0.05)
  u_y_uhp <- rnorm(J, 0, 0.02)
  tilde_c <- rnorm(J, 0, 0.01)
  
  beta_X_true <- numeric(J)
  beta_Y_true <- numeric(J)
  
  for (j in 1:J) {
    if (components[j] == 1) {
      beta_X_true[j] <- u_x[j]
      beta_Y_true[j] <- theta_true * u_x[j]
    } else if (components[j] == 2) {
      beta_X_true[j] <- u_x[j]
      beta_Y_true[j] <- theta_true * u_x[j] + u_y_uhp[j]
    } else if (components[j] == 3) {
      beta_X_true[j] <- u_x[j]
      beta_Y_true[j] <- beta2_true * u_x[j] + tilde_c[j]
    } else if (components[j] == 4) {
      beta_X_true[j] <- u_x[j]
      beta_Y_true[j] <- beta2_true * u_x[j] + tilde_c[j] + u_y_uhp[j]
    } else if (components[j] == 5) {
      beta_X_true[j] <- 0
      beta_Y_true[j] <- u_y_uhp[j]
    } else {
      beta_X_true[j] <- 0
      beta_Y_true[j] <- 0
    }
  }
  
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
    beta2_true = beta2_true,
    delta_true = delta_true
  ))
}

################################################################################
# 示例运行
################################################################################

cat("\n>>> MR Model Comparison Code (cmdstanr) Loaded Successfully\n")
cat(">>> First compile models: compiled_models <- compile_stan_models()\n")
cat(">>> Then run: results <- run_mr_model_comparison(..., compiled_models = compiled_models)\n\n")