################################################################################
# 完整版：智能Dirichlet先验 + 条件多峰选择
################################################################################

library(rstan)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

# Stan模型代码（不变）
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
}

parameters {
  real theta_raw;
  real c_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  simplex[6] pi;
}

transformed parameters {
  real theta = theta_raw * sigma_theta_c;
  real c = c_raw * sigma_theta_c;
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[6];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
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
    
    log_lik_components[1] = multi_normal_lpdf(beta_hat | [0,0]', V[1] + Sigma_obs);
    log_lik_components[2] = multi_normal_lpdf(beta_hat | [0,0]', V[2] + Sigma_obs);
    log_lik_components[3] = multi_normal_lpdf(beta_hat | [0,0]', V[3] + Sigma_obs);
    log_lik_components[4] = multi_normal_lpdf(beta_hat | [0,0]', V[4] + Sigma_obs);
    log_lik_components[5] = multi_normal_lpdf(beta_hat | [0,0]', V[5] + Sigma_obs);
    log_lik_components[6] = multi_normal_lpdf(beta_hat | [0,0]', V[6] + Sigma_obs);
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}
"

################################################################################
# 自适应阈值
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
# 智能Dirichlet先验
################################################################################

compute_smart_dirichlet_prior <- function(beta_X, beta_Y, se_X, se_Y, 
                                         p_X = NULL, p_Y = NULL,
                                         pval_threshold_X = NULL,
                                         pval_threshold_Y = NULL,
                                         prior_strength = 1.0) {
  
  J <- length(beta_X)
  
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  if (is.null(p_Y)) p_Y <- 2 * pnorm(-abs(beta_Y / se_Y))
  
  cat("\n===== Smart Dirichlet Prior =====\n")
  
  thresholds <- determine_adaptive_thresholds(p_X, p_Y, pval_threshold_X, pval_threshold_Y)
  thresh_X_strong <- thresholds$thresh_X_strong
  thresh_Y_sig <- thresholds$thresh_Y_sig
  thresh_weak <- thresholds$thresh_weak
  
  X_strong <- p_X < thresh_X_strong
  X_weak <- p_X > thresh_weak
  Y_sig <- p_Y < thresh_Y_sig
  Y_weak <- p_Y > thresh_weak
  
  n_quad1 <- sum(X_strong & Y_sig)
  n_quad2 <- sum(X_strong & Y_weak)
  n_quad3 <- sum(X_weak & Y_sig)
  n_quad4 <- sum(X_weak & Y_weak)
  
  cat(sprintf("\nQuadrant classification (J=%d):\n", J))
  cat(sprintf("  ① X-strong & Y-sig:  %3d (%.1f%%) [Causal or Pleiotropy?]\n", 
              n_quad1, 100*n_quad1/J))
  cat(sprintf("  ② X-strong & Y-weak: %3d (%.1f%%) [Clean Valid IVs!]\n", 
              n_quad2, 100*n_quad2/J))
  cat(sprintf("  ③ X-weak & Y-sig:    %3d (%.1f%%) [UHP]\n", 
              n_quad3, 100*n_quad3/J))
  cat(sprintf("  ④ X-weak & Y-weak:   %3d (%.1f%%) [Null]\n", 
              n_quad4, 100*n_quad4/J))
  
  median_p_X <- median(p_X)
  median_p_Y <- median(p_Y)
  p_ratio <- median_p_Y / median_p_X
  
  cat(sprintf("\nP-value distributions:\n"))
  cat(sprintf("  Median p_X: %.2e\n", median_p_X))
  cat(sprintf("  Median p_Y: %.2e\n", median_p_Y))
  cat(sprintf("  Ratio (p_Y/p_X): %.2f", p_ratio))
  
  if (p_ratio > 5) {
    cat(" [Y much weaker]\n")
  } else if (p_ratio < 0.2) {
    cat(" [Y stronger - caution!]\n")
  } else {
    cat("\n")
  }
  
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
  
  alpha_pi <- rep(1, 6)
  
  cat(sprintf("\nDirichlet heuristics:\n"))
  
  prop_null <- n_quad4 / J
  if (prop_null > 0.2) {
    alpha_pi[6] <- alpha_pi[6] + 3 * (prop_null / 0.2)
    cat(sprintf("  [1] Null %.1f%% → α₆ += %.2f\n", 100*prop_null, 3*(prop_null/0.2)))
  }
  
  prop_uhp <- n_quad3 / J
  if (prop_uhp > 0.05) {
    alpha_pi[5] <- alpha_pi[5] + 2 * (prop_uhp / 0.05)
    cat(sprintf("  [2] UHP %.1f%% → α₅ += %.2f\n", 100*prop_uhp, 2*(prop_uhp/0.05)))
  }
  
  prop_valid_clean <- n_quad2 / J
  if (prop_valid_clean > 0.1) {
    alpha_pi[1] <- alpha_pi[1] + 5 * (prop_valid_clean / 0.1)
    cat(sprintf("  [3] Clean Valid IVs %.1f%% → α₁ += %.2f [Strong!]\n", 
                100*prop_valid_clean, 5*(prop_valid_clean/0.1)))
  }
  
  prop_ambiguous <- n_quad1 / J
  if (prop_ambiguous > 0.1) {
    if (pleiotropy_detected) {
      alpha_pi[3] <- alpha_pi[3] + 3 * (prop_ambiguous / 0.1)
      alpha_pi[4] <- alpha_pi[4] + 1.5 * (prop_ambiguous / 0.1)
      cat(sprintf("  [4] X-strong Y-strong %.1f%% + Pleiotropy → α₃,₄ += %.2f, %.2f\n", 
                  100*prop_ambiguous, 3*(prop_ambiguous/0.1), 1.5*(prop_ambiguous/0.1)))
    } else {
      alpha_pi[1] <- alpha_pi[1] + 3 * (prop_ambiguous / 0.1)
      alpha_pi[2] <- alpha_pi[2] + 1 * (prop_ambiguous / 0.1)
      cat(sprintf("  [4] X-strong Y-strong %.1f%%, no pleiotropy → α₁,₂ += %.2f, %.2f\n", 
                  100*prop_ambiguous, 3*(prop_ambiguous/0.1), 1*(prop_ambiguous/0.1)))
    }
  }
  
  if (p_ratio > 10 && n_quad2 > n_quad1) {
    alpha_pi[1] <- alpha_pi[1] + 2
    cat(sprintf("  [5] Y much weaker (ratio=%.1f) → α₁ += 2\n", p_ratio))
  }
  
  if (p_ratio < 0.5 && n_quad3 > 0.1 * J) {
    alpha_pi[5] <- alpha_pi[5] + 2
    cat(sprintf("  [6] Y stronger (ratio=%.2f) [Caution!] → α₅ += 2\n", p_ratio))
  }
  
  if (J < 50) {
    alpha_pi <- alpha_pi * 2
    cat(sprintf("  [7] Small sample (J=%d) → ×2\n", J))
  } else if (J > 500) {
    alpha_pi <- alpha_pi * 0.5
    cat(sprintf("  [7] Large sample (J=%d) → ×0.5\n", J))
  }
  
  alpha_pi <- alpha_pi * prior_strength
  if (prior_strength != 1.0) {
    cat(sprintf("  [8] User strength: ×%.2f\n", prior_strength))
  }
  
  alpha_pi <- pmax(alpha_pi, 0.5)
  
  cat(sprintf("\nFinal alpha_pi:\n"))
  comp_names <- c("Valid", "Valid+UHP", "CHP", "CHP+UHP", "UHP", "Null")
  for (i in 1:6) {
    cat(sprintf("  %10s: α=%.2f → E[π]=%.3f\n", 
                comp_names[i], alpha_pi[i], alpha_pi[i]/sum(alpha_pi)))
  }
  
  return(list(
    alpha_pi = alpha_pi,
    thresholds = thresholds,
    classification = list(
      n_quad1 = n_quad1, n_quad2 = n_quad2,
      n_quad3 = n_quad3, n_quad4 = n_quad4
    ),
    p_ratio = p_ratio,
    ratio_est = ratio_est,
    pleiotropy_detected = pleiotropy_detected
  ))
}

compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL) {
  J <- length(beta_X)
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  
  thresholds <- determine_adaptive_thresholds(p_X, 2*pnorm(-abs(beta_Y/se_Y)))
  S_liberal <- which(p_X < thresholds$thresh_X_strong)
  
  if (length(S_liberal) >= 5) {
    gamma_max <- max(abs(beta_Y[S_liberal] / beta_X[S_liberal]), na.rm = TRUE)
    sigma_theta_c <- min(gamma_max / 1.96, 2)
  } else { sigma_theta_c <- 1 }
  
  S_strong <- S_liberal
  if (length(S_strong) >= 3) {
    sigma_x_sq_hat <- max(var(beta_X[S_strong]) - mean(se_X[S_strong]^2), 1e-6)
    a_x <- 3; b_x <- 2 * sigma_x_sq_hat
  } else { a_x <- 2; b_x <- 0.1 }
  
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
      } else { a_y <- 2; b_y <- 0.1 }
    }, error = function(e) { a_y <<- 2; b_y <<- 0.1 })
  } else { a_y <- 2; b_y <- 0.1 }
  
  return(list(sigma_theta_c = sigma_theta_c, a_x = a_x, b_x = b_x, 
              a_y = a_y, b_y = b_y))
}

################################################################################
# 收敛检查（先执行）
################################################################################

check_convergence <- function(fit) {
  cat("\n===== Convergence Diagnostics =====\n")
  summary_fit <- summary(fit)$summary
  
  key_params <- c("theta", "c", "sigma_x_sq", "sigma_y_sq")
  key_params <- key_params[key_params %in% rownames(summary_fit)]
  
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
  
  return(list(converged = converged, issues = issues))
}

################################################################################
# 条件多峰检测（仅在不收敛时）
################################################################################

check_posterior_modality <- function(fit, converged) {
  samples_array <- extract(fit, permuted = FALSE)
  all_theta <- as.vector(samples_array[,,"theta"])
  
  cat("\n===== Posterior Modality Check =====\n")
  
  if (var(all_theta) < 1e-10) {
    cat("Theta variance too small, using all samples\n")
    return(list(multimodal = FALSE, selected_samples = all_theta, 
                all_samples = all_theta, mode_selection_performed = FALSE))
  }
  
  # 关键修改：只在不收敛时进行模态选择
  if (converged) {
    cat("Chains converged → Using all samples (no mode selection)\n")
    return(list(multimodal = FALSE, selected_samples = all_theta, 
                all_samples = all_theta, mode_selection_performed = FALSE))
  }
  
  # 不收敛 → 进行多峰检测
  cat("Chains did not converge → Checking for multiple modes...\n")
  
  bic_values <- numeric(3)
  gmm_models <- list()
  for (k in 1:3) {
    tryCatch({
      gmm <- Mclust(all_theta, G = k, verbose = FALSE)
      bic_values[k] <- gmm$bic
      gmm_models[[k]] <- gmm
    }, error = function(e) { bic_values[k] <- -Inf })
  }
  
  best_k <- which.max(bic_values)
  cat(sprintf("Detected %d mode(s) via GMM-BIC\n", best_k))
  
  if (best_k > 1) {
    gmm <- gmm_models[[best_k]]
    mode_info_list <- list()
    
    for (mode in 1:best_k) {
      mode_mean <- gmm$parameters$mean[mode]
      dens <- density(all_theta, n = 512)
      closest_idx <- which.min(abs(dens$x - mode_mean))
      peak_density <- dens$y[closest_idx]
      
      distances_to_modes <- sapply(1:best_k, function(m) {
        abs(all_theta - gmm$parameters$mean[m])
      })
      mode_assignment <- apply(distances_to_modes, 1, which.min)
      mode_samples <- all_theta[mode_assignment == mode]
      
      mode_info_list[[mode]] <- list(
        samples = mode_samples,
        mean = mode_mean,
        sd = sd(mode_samples),
        peak_density = peak_density,
        proportion = length(mode_samples) / length(all_theta)
      )
      
      cat(sprintf("  Mode %d: mean=%.4f, SD=%.4f, density=%.2f, prop=%.1f%%\n",
                  mode, mode_mean, sd(mode_samples), peak_density, 
                  100 * length(mode_samples) / length(all_theta)))
    }
    
    peak_densities <- sapply(mode_info_list, function(x) x$peak_density)
    best_mode <- which.max(peak_densities)
    
    cat(sprintf(">>> Selected Mode %d (highest density)\n", best_mode))
    
    return(list(
      multimodal = TRUE,
      n_modes = best_k,
      selected_mode = best_mode,
      selected_samples = mode_info_list[[best_mode]]$samples,
      all_samples = all_theta,
      mode_info = mode_info_list,
      mode_selection_performed = TRUE
    ))
  } else {
    cat("Unimodal posterior → Using all samples\n")
    return(list(multimodal = FALSE, selected_samples = all_theta, 
                all_samples = all_theta, mode_selection_performed = FALSE))
  }
}

get_initial_values <- function(beta_X, beta_Y, se_X, se_Y, priors, n_chains = 8) {
  valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & se_X > 0 & se_Y > 0
  if (sum(valid_idx) >= 5) {
    weights <- 1 / (se_Y[valid_idx]^2)
    theta_ivw <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / 
                 sum(weights * beta_X[valid_idx]^2)
    if (!is.finite(theta_ivw)) theta_ivw <- 0
    else theta_ivw <- max(min(theta_ivw, 2), -2)
  } else { theta_ivw <- 0 }
  
  init_list <- lapply(1:n_chains, function(chain_id) {
    if (chain_id <= n_chains/4) theta_init <- theta_ivw + rnorm(1, -0.3, 0.1)
    else if (chain_id <= n_chains/2) theta_init <- theta_ivw + rnorm(1, 0, 0.1)
    else if (chain_id <= 3*n_chains/4) theta_init <- theta_ivw + rnorm(1, 0.3, 0.1)
    else theta_init <- theta_ivw + rnorm(1, 0.6, 0.1)
    
    list(
      theta_raw = theta_init / priors$sigma_theta_c,
      c_raw = rnorm(1, 0, 0.2),
      sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
      sigma_y_sq = abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2)),
      pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi))
    )
  })
  return(init_list)
}

################################################################################
# 主分析函数（修改顺序：先收敛检查，再条件多峰）
################################################################################

run_mr_analysis <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, 
                            p_X = NULL, p_Y = NULL,
                            pval_threshold_X = NULL,
                            pval_threshold_Y = NULL,
                            prior_strength = 1.0,
                            n_chains = 8, iter = 3000, warmup = 1500) {
  
  cat("==================================================\n")
  cat("MR Analysis: Mc4 Model with Smart Priors\n")
  cat("==================================================\n\n")
  
  cat("Step 1: Computing priors...\n")
  
  dirichlet_info <- compute_smart_dirichlet_prior(
    beta_X, beta_Y, se_X, se_Y, p_X, p_Y,
    pval_threshold_X, pval_threshold_Y, prior_strength
  )
  
  other_priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X)
  priors <- c(other_priors, list(alpha_pi = dirichlet_info$alpha_pi))
  
  cat(sprintf("\n  sigma(theta,c) = %.4f\n", priors$sigma_theta_c))
  cat(sprintf("  E[sigma^2_x] = %.6f\n", priors$b_x / priors$a_x))
  cat(sprintf("  E[sigma^2_y] = %.6f\n", priors$b_y / priors$a_y))
  
  cat("\nStep 2: MCMC estimation...\n")
  
  J <- length(beta_X)
  stan_data <- list(
    J = J, beta_X_hat = beta_X, beta_Y_hat = beta_Y,
    se_X = se_X, se_Y = se_Y, rho_e = rho_e,
    sigma_theta_c = priors$sigma_theta_c,
    a_x = priors$a_x, b_x = priors$b_x,
    a_y = priors$a_y, b_y = priors$b_y,
    alpha_pi = priors$alpha_pi
  )
  
  init_values <- get_initial_values(beta_X, beta_Y, se_X, se_Y, priors, n_chains)
  
  fit <- stan(
    model_code = stan_model_code,
    data = stan_data,
    iter = iter, warmup = warmup, chains = n_chains,
    cores = min(n_chains, parallel::detectCores()),
    init = init_values,
    control = list(adapt_delta = 0.95, max_treedepth = 12),
    verbose = FALSE, refresh = 0
  )
  
  # 先检查收敛
  conv_result <- check_convergence(fit)
  
  # 然后根据收敛情况决定是否进行多峰选择
  modality_result <- check_posterior_modality(fit, conv_result$converged)
  
  cat("\nStep 3: Extracting theta estimates...\n")
  
  theta_samples <- modality_result$selected_samples
  
  theta_mean <- mean(theta_samples)
  theta_se <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  
  z_wald <- theta_mean / theta_se
  p_wald <- 2 * pnorm(-abs(z_wald))
  
  prob_positive <- mean(theta_samples > 0)
  prob_negative <- mean(theta_samples < 0)
  prob_nonzero <- mean(theta_samples != 0)
  
  pi_samples <- extract(fit, "pi")$pi
  pi_mean <- colMeans(pi_samples)
  pi_sd <- apply(pi_samples, 2, sd)
  
  cat("\n==================================================\n")
  cat("Causal Effect Inference (theta)\n")
  cat("==================================================\n")
  
  if (modality_result$mode_selection_performed) {
    cat(sprintf(">>> Multimodal posterior detected (%d modes)\n", modality_result$n_modes))
    cat(sprintf(">>> Using Mode %d (n=%d samples)\n\n", 
                modality_result$selected_mode, length(theta_samples)))
  } else {
    cat(">>> Using all samples (n=%d)\n\n", length(theta_samples))
  }
  
  cat(sprintf("Estimate: theta = %.4f (SE = %.4f)\n", theta_mean, theta_se))
  cat(sprintf("95%% CI: [%.4f, %.4f]\n", theta_ci[1], theta_ci[2]))
  cat(sprintf("\nWald test: Z = %.4f, P = %.4e %s\n", 
              z_wald, p_wald, ifelse(p_wald < 0.05, "***", "")))
  cat(sprintf("\nPosterior probabilities:\n"))
  cat(sprintf("  P(theta > 0) = %.4f\n", prob_positive))
  cat(sprintf("  P(theta < 0) = %.4f\n", prob_negative))
  cat(sprintf("  P(theta != 0) = %.4f\n", prob_nonzero))
  
  causal_evidence <- (p_wald < 0.05)
  
  cat("\n==================================================\n")
  cat("Conclusion\n")
  cat("==================================================\n")
  cat(sprintf("%s\n", ifelse(causal_evidence, 
                            "[+] Significant causal effect (P < 0.05)", 
                            "[-] No significant causal effect (P >= 0.05)")))
  
  return(list(
    fit = fit,
    priors = priors,
    dirichlet_info = dirichlet_info,
    modality_result = modality_result,
    convergence = conv_result,
    pi_posterior = list(mean = pi_mean, sd = pi_sd),
    theta = list(
      mean = theta_mean,
      se = theta_se,
      ci = theta_ci,
      z = z_wald,
      p_value = p_wald,
      prob_positive = prob_positive,
      prob_negative = prob_negative,
      samples = theta_samples
    ),
    causal_evidence = causal_evidence
  ))
}

################################################################################
# 绘图函数（根据是否进行模态选择调整显示）
################################################################################

plot_theta_diagnostics <- function(result) {
  
  fit <- result$fit
  samples_array <- extract(fit, permuted = FALSE)
  n_chains <- dim(samples_array)[2]
  colors_chain <- rainbow(n_chains)
  
  par(mfrow = c(2, 3), mar = c(4, 4, 2, 1))
  
  # 1. Trace plot
  plot(1, type = "n", 
       xlim = c(0, dim(samples_array)[1]), 
       ylim = range(samples_array[,,"theta"]),
       main = "theta Trace", xlab = "Iteration", ylab = "theta")
  for (chain in 1:n_chains) {
    lines(samples_array[, chain, "theta"], col = colors_chain[chain], lwd = 0.5)
  }
  abline(h = result$theta$mean, col = "red", lwd = 2)
  legend("topright", "Mean", col = "red", lty = 1, lwd = 2, cex = 0.7)
  
  # 2. Posterior distribution
  if (result$modality_result$mode_selection_performed) {
    # 不收敛 + 多峰 → 显示所有模态和选中的模态
    all_theta <- result$modality_result$all_samples
    hist(all_theta, breaks = 50, col = "lightgray", border = "white",
         main = "theta Posterior (All Modes)", xlab = "theta", freq = FALSE)
    lines(density(result$theta$samples), col = "blue", lwd = 2)
    abline(v = result$theta$mean, col = "red", lwd = 2)
    abline(v = 0, col = "black", lty = 2)
    legend("topright", c("Selected mode", "Mean", "Zero"), 
           col = c("blue", "red", "black"), lty = c(1, 1, 2), lwd = c(2, 2, 1), cex = 0.7)
  } else {
    # 收敛或单峰 → 显示所有样本
    hist(result$theta$samples, breaks = 50, col = "lightblue", border = "white",
         main = "theta Posterior", xlab = "theta", freq = FALSE)
    abline(v = result$theta$mean, col = "red", lwd = 2)
    abline(v = result$theta$ci, col = "red", lty = 2)
    abline(v = 0, col = "black", lty = 2)
    legend("topright", c("Mean", "95% CI", "Zero"), 
           col = c("red", "red", "black"), lty = c(1, 2, 2), lwd = c(2, 1, 1), cex = 0.7)
  }
  
  # 3. ACF
  acf(result$theta$samples, main = "theta ACF", lag.max = 30)
  
  # 4. Posterior density curve
  dens <- density(result$theta$samples)
  plot(dens, main = "theta Density", xlab = "theta", ylab = "Density", 
       lwd = 2, col = "blue")
  abline(v = result$theta$mean, col = "red", lwd = 2)
  abline(v = result$theta$ci, col = "red", lty = 2)
  abline(v = 0, col = "black", lty = 2, lwd = 2)
  polygon(c(dens$x[dens$x > 0], 0), c(dens$y[dens$x > 0], 0), 
          col = adjustcolor("green", alpha.f = 0.3), border = NA)
  text(par("usr")[2]*0.7, par("usr")[4]*0.9, 
       sprintf("P(theta>0)=%.3f", result$theta$prob_positive), pos = 2, cex = 0.9)
  
  # 5. Running mean
  running_mean <- cumsum(result$theta$samples) / seq_along(result$theta$samples)
  plot(running_mean, type = "l", main = "theta Running Mean", 
       xlab = "Iteration", ylab = "Running Mean", col = "blue", lwd = 1.5)
  abline(h = result$theta$mean, col = "red", lwd = 2, lty = 2)
  
  # 6. Dirichlet Prior vs Posterior
  pi_prior <- result$priors$alpha_pi / sum(result$priors$alpha_pi)
  pi_post <- result$pi_posterior$mean
  comp_names <- c("Valid", "V+UHP", "CHP", "C+UHP", "UHP", "Null")
  
  bp <- barplot(rbind(pi_prior, pi_post), beside = TRUE, names.arg = comp_names,
                col = c("lightgray", "steelblue"), 
                main = "Component Weights",
                ylab = "Probability", las = 2, 
                ylim = c(0, max(c(pi_prior, pi_post)) * 1.2),
                legend.text = c("Prior", "Posterior"),
                args.legend = list(x = "topright", cex = 0.6, bty = "n"))
  
  par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)
  
  cat("\n>>> Plotting completed\n")
}

################################################################################
# 模拟数据
################################################################################

simulate_mr_data <- function(J = 150, theta_true = 0, c_true = 0.25,
                             prop_valid = 0.5, prop_uhp = 0.2, 
                             prop_chp = 0.15, prop_null = 0.15) {
  
  components <- sample(1:4, J, replace = TRUE, 
                      prob = c(prop_valid, prop_uhp, prop_chp, 
                              1 - prop_valid - prop_uhp - prop_chp))
  
  n_null <- round(J * prop_null)
  if (n_null > 0) {
    null_idx <- sample(J, n_null)
    components[null_idx] <- 6
  }
  
  u_x <- rnorm(J, 0, 0.05)
  u_y_uhp <- rnorm(J, 0, 0.02)
  
  beta_X_true <- u_x
  beta_Y_true <- numeric(J)
  
  for (j in 1:J) {
    if (components[j] == 1) {
      beta_Y_true[j] <- theta_true * u_x[j]
    } else if (components[j] == 2) {
      beta_Y_true[j] <- theta_true * u_x[j] + u_y_uhp[j]
    } else if (components[j] == 3) {
      beta_Y_true[j] <- (theta_true + c_true) * u_x[j]
    } else if (components[j] == 4) {
      beta_Y_true[j] <- (theta_true + c_true) * u_x[j] + u_y_uhp[j]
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
    c_true = c_true
  ))
}

################################################################################
# 运行分析
################################################################################

set.seed(12345)
sim_data <- simulate_mr_data(J = 150, theta_true = -0.25, c_true = 0.25, prop_valid = 0.1, prop_uhp = 0.1, 
                             prop_chp = 0.1, prop_null = 0.7)

cat(sprintf("True parameters: theta = %.3f, c = %.3f\n\n", 
            sim_data$theta_true, sim_data$c_true))

result <- run_mr_analysis(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0,
  pval_threshold_X = NULL,
  pval_threshold_Y = NULL,
  prior_strength = 1.0,
  n_chains = 8,
  iter = 5000,
  warmup = 1500
)

cat("\n===== Analysis Complete =====\n")
pdf("/home/yww/MR-MixBayes2/diagnostic.pdf", width = 12, height = 8)
plot_theta_diagnostics(result)
dev.off()