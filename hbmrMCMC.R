################################################################################
# 简化版：仅Mc4模型 + theta推断
################################################################################

library(rstan)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

# Stan模型代码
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

# 辅助函数
compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL) {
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
              a_y = a_y, b_y = b_y, alpha_pi = c(5, 1, 1, 1, 0.5, 0.5)))
}

check_posterior_modality <- function(fit) {
  samples_array <- extract(fit, permuted = FALSE)
  all_theta <- as.vector(samples_array[,,"theta"])
  
  cat("\n===== Posterior Modality Check =====\n")
  
  if (var(all_theta) < 1e-10) {
    cat("Theta variance too small, assuming unimodal\n")
    return(list(multimodal = FALSE, selected_samples = all_theta))
  }
  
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
      mode_info = mode_info_list
    ))
  } else {
    cat("Unimodal posterior\n")
    return(list(multimodal = FALSE, selected_samples = all_theta, all_samples = all_theta))
  }
}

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
# 简化的主分析函数
################################################################################

run_mr_analysis <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, p_X = NULL,
                            n_chains = 8, iter = 3000, warmup = 1500) {
  
  cat("==================================================\n")
  cat("MR Analysis: Mc4 Model (6 components)\n")
  cat("==================================================\n\n")
  
  cat("Step 1: Computing empirical priors...\n")
  priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X)
  cat(sprintf("  sigma(theta,c) = %.4f\n", priors$sigma_theta_c))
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
  
  conv_result <- check_convergence(fit)
  modality_result <- check_posterior_modality(fit)
  
  cat("\nStep 3: Extracting theta estimates...\n")
  
  theta_samples <- modality_result$selected_samples
  
  theta_mean <- mean(theta_samples)
  theta_se <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  
  # Wald test
  z_wald <- theta_mean / theta_se
  p_wald <- 2 * pnorm(-abs(z_wald))
  
  # Posterior probability
  prob_positive <- mean(theta_samples > 0)
  prob_negative <- mean(theta_samples < 0)
  prob_nonzero <- mean(theta_samples != 0)
  
  cat("\n==================================================\n")
  cat("Causal Effect Inference (theta)\n")
  cat("==================================================\n")
  
  if (modality_result$multimodal) {
    cat(sprintf(">>> Multimodal posterior detected (%d modes)\n", modality_result$n_modes))
    cat(sprintf(">>> Using Mode %d (n=%d samples)\n\n", 
                modality_result$selected_mode, length(theta_samples)))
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
    modality_result = modality_result,
    convergence = conv_result,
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
# 简化的绘图函数（只展示theta）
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
  
  # 2. Posterior distribution (all samples)
  if (result$modality_result$multimodal) {
    all_theta <- result$modality_result$all_samples
    hist(all_theta, breaks = 50, col = "lightgray", border = "white",
         main = "theta Posterior (All Modes)", xlab = "theta", freq = FALSE)
    lines(density(result$theta$samples), col = "blue", lwd = 2)
    abline(v = result$theta$mean, col = "red", lwd = 2)
    abline(v = 0, col = "black", lty = 2)
    legend("topright", c("Selected mode", "Mean", "Zero"), 
           col = c("blue", "red", "black"), lty = c(1, 1, 2), lwd = c(2, 2, 1), cex = 0.7)
  } else {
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
  
  # 6. Summary text
  plot.new()
  text_lines <- c(
    "=== Summary ===\n",
    sprintf("theta = %.4f", result$theta$mean),
    sprintf("SE = %.4f", result$theta$se),
    sprintf("95%% CI: [%.3f, %.3f]", result$theta$ci[1], result$theta$ci[2]),
    "",
    sprintf("Z = %.4f", result$theta$z),
    sprintf("P-value = %.4e", result$theta$p_value),
    "",
    sprintf("P(theta>0) = %.3f", result$theta$prob_positive),
    "",
    ifelse(result$causal_evidence, "[+] Significant", "[-] Not significant")
  )
  text(0.5, 0.5, paste(text_lines, collapse = "\n"), 
       cex = 0.9, family = "mono", adj = c(0.5, 0.5))
  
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
sim_data <- simulate_mr_data(J = 1000, theta_true = 0, c_true = 0.25)

cat(sprintf("True parameters: theta = %.3f, c = %.3f\n\n", 
            sim_data$theta_true, sim_data$c_true))

result <- run_mr_analysis(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0,
  n_chains = 8,
  iter = 5000,
  warmup = 1500
)

cat("\n===== Analysis Complete =====\n")
pdf("/home/yww/MR-MixBayes2/diagnostic.pdf")
plot_theta_diagnostics(result)
dev.off()