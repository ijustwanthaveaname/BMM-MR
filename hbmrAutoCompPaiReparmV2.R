################################################################################
# 完整版：自适应组件MR模型 - 修复版
################################################################################

library(rstan)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

################################################################################
# 多版本Stan模型代码
################################################################################

# 6组件Stan模型（保持不变）
stan_model_6comp <- "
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
  vector<lower=0>[6] alpha_pi;
}

parameters {
  real theta_raw;
  real beta2_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  real<lower=0> sigma_tilde_c_sq;
  simplex[6] pi;
}

transformed parameters {
  real theta = theta_raw * sigma_theta_c;
  real beta2 = beta2_raw * sigma_theta_c;
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[6];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[6] log_lik_components;
  
  // 参数先验
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // 组件1: Valid IV
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;
  
  // 组件2: Valid IV + UHP
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  // 组件3: Valid IV + CHP
  V[3][1,1] = sigma_x_sq;
  V[3][1,2] = beta2 * sigma_x_sq;
  V[3][2,1] = beta2 * sigma_x_sq;
  V[3][2,2] = beta2 * beta2 * sigma_x_sq + sigma_tilde_c_sq;
  
  // 组件4: Valid IV + UHP + CHP
  V[4][1,1] = sigma_x_sq;
  V[4][1,2] = beta2 * sigma_x_sq;
  V[4][2,1] = beta2 * sigma_x_sq;
  V[4][2,2] = beta2 * beta2 * sigma_x_sq + sigma_tilde_c_sq + sigma_y_sq;
  
  // 组件5: UHP only
  V[5][1,1] = epsilon;
  V[5][1,2] = 0;
  V[5][2,1] = 0;
  V[5][2,2] = sigma_y_sq;
  
  // 组件6: Null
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
    
    for (k in 1:6) {
      log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
    }
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}

generated quantities {
  real delta = beta2 - theta;
  vector[J] log_lik;  // 用于模型比较
  
  {
    real epsilon = 1e-4;
    matrix[2,2] V[6];
    matrix[2,2] Sigma_obs;
    vector[2] beta_hat;
    vector[6] log_lik_components;
    
    // 重新计算V矩阵
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq;
    
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = theta * sigma_x_sq;
    V[2][2,1] = theta * sigma_x_sq;
    V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
    
    V[3][1,1] = sigma_x_sq;
    V[3][1,2] = beta2 * sigma_x_sq;
    V[3][2,1] = beta2 * sigma_x_sq;
    V[3][2,2] = beta2 * beta2 * sigma_x_sq + sigma_tilde_c_sq;
    
    V[4][1,1] = sigma_x_sq;
    V[4][1,2] = beta2 * sigma_x_sq;
    V[4][2,1] = beta2 * sigma_x_sq;
    V[4][2,2] = beta2 * beta2 * sigma_x_sq + sigma_tilde_c_sq + sigma_y_sq;
    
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
      
      for (k in 1:6) {
        log_lik_components[k] = multi_normal_lpdf(beta_hat | [0,0]', V[k] + Sigma_obs);
      }
      
      log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
    }
  }
}
"

# 4组件Stan模型（修正注释）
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
  
  // ✅ 新增：约束确保可识别性
  real<lower=0> tau1_sq = sigma_y_sq;
  real<lower=tau1_sq> tau2_sq = sigma_y_sq + sigma_tilde_c_sq;
}

model {
  real epsilon = 1e-6;
  matrix[2,2] V[4];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[4] log_lik_components;
  
  // 参数先验 - 收紧先验
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // ✅ 修复：明确的组件定义
  // 组件1: Valid IVs (无UHP)
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq;  // ❌ 移除sigma_y_sq
  
  // 组件2: Valid IVs with UHP
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = theta * sigma_x_sq;
  V[2][2,1] = theta * sigma_x_sq;
  V[2][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  // 组件3: IVs with CHP (可能有UHP)
  V[3][1,1] = sigma_x_sq;
  V[3][1,2] = beta2 * sigma_x_sq;
  V[3][2,1] = beta2 * sigma_x_sq;
  V[3][2,2] = beta2 * beta2 * sigma_x_sq + tau2_sq;  // 使用约束后的方差
  
  // 组件4: Null/UHP only
  V[4][1,1] = epsilon;
  V[4][1,2] = 0;
  V[4][2,1] = 0;
  V[4][2,2] = sigma_y_sq;  // UHP only有Y方差
  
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
"

# // ✅ 改进的3组件Stan模型 - 更稳健的设定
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
  real<lower=0> a_tilde_c;
  real<lower=0> b_tilde_c;
  vector<lower=0>[3] alpha_pi;
}

parameters {
  real theta_raw;
  real beta2_raw;
  real<lower=0> sigma_x_sq;
  real<lower=0> sigma_y_sq;
  real<lower=0> sigma_tilde_c_sq;
  simplex[3] pi;
}

transformed parameters {
  real theta = theta_raw * sigma_theta_c;
  real beta2 = beta2_raw * sigma_theta_c;
  real delta = beta2 - theta;
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[3];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[3] log_lik_components;
  
  // ✅ 更紧的先验 - 特别是对小样本
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // ✅ 重新设计的组件结构 - 更稳健
  // 组件1: Valid IVs (可能包含轻微UHP)
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq + 0.5 * sigma_y_sq;  // 部分UHP
  
  // 组件2: IVs with CHP (强多效性)
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = beta2 * sigma_x_sq;
  V[2][2,1] = beta2 * sigma_x_sq;
  V[2][2,2] = beta2 * beta2 * sigma_x_sq + 2.0 * sigma_tilde_c_sq;  // 强CHP信号
  
  // 组件3: Weak/Null IVs
  V[3][1,1] = epsilon;
  V[3][1,2] = 0;
  V[3][2,1] = 0;
  V[3][2,2] = 0.5 * sigma_y_sq;  // 允许弱UHP信号
  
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
  
  {
    real epsilon = 1e-4;
    matrix[2,2] V[3];
    matrix[2,2] Sigma_obs;
    vector[2] beta_hat;
    vector[3] log_lik_components;
    
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq + 0.5 * sigma_y_sq;
    
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = beta2 * sigma_x_sq;
    V[2][2,1] = beta2 * sigma_x_sq;
    V[2][2,2] = beta2 * beta2 * sigma_x_sq + 2.0 * sigma_tilde_c_sq;
    
    V[3][1,1] = epsilon;
    V[3][1,2] = 0;
    V[3][2,1] = 0;
    V[3][2,2] = 0.5 * sigma_y_sq;
    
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
      
      log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
    }
  }
}
"

################################################################################
# ✅ 修复：自适应组件选择函数 - 改进逻辑
################################################################################

select_optimal_components <- function(beta_X, beta_Y, se_X, se_Y, 
                                     max_components = 6,
                                     ratio_sd_threshold = 0.5,
                                     prop_null_threshold = 0.2) {
  
  cat("\n=== Adaptive Component Selection ===\n")
  
  J <- length(beta_X)
  z_scores_X <- beta_X / se_X
  z_scores_Y <- beta_Y / se_Y
  
  # 特征1: 有效工具变量的比例
  prop_strong_ivs <- mean(abs(z_scores_X) > 4)
  
  # 特征2: UHP证据（通过MR-Egger截距）
  strong_snps <- which(abs(z_scores_X) > 4)
  uhp_evidence <- FALSE
  if (length(strong_snps) >= 10) {
    weights <- 1 / se_Y[strong_snps]^2
    tryCatch({
      egger_fit <- lm(beta_Y[strong_snps] ~ beta_X[strong_snps], weights = weights)
      egger_intercept <- abs(coef(egger_fit)[1])
      se_intercept <- summary(egger_fit)$coefficients[1,2]
      uhp_evidence <- (egger_intercept / se_intercept) > 1.96
    }, error = function(e) {
      uhp_evidence <<- FALSE
    })
  }
  
  # 特征3: CHP证据（通过比率离散度）
  ratios <- beta_Y / beta_X
  valid_ratios <- ratios[is.finite(ratios) & abs(z_scores_X) > 2]
  if (length(valid_ratios) >= 5) {
    ratio_sd <- sd(valid_ratios, na.rm = TRUE)
    chp_evidence <- ratio_sd > ratio_sd_threshold
  } else {
    ratio_sd <- 0
    chp_evidence <- FALSE
  }
  
  # 特征4: 零工具的比例
  prop_null <- mean(abs(z_scores_X) < 2 & abs(z_scores_Y) < 2)
  
  cat(sprintf("Data characteristics:\n"))
  cat(sprintf("  Sample size: J = %d\n", J))
  cat(sprintf("  Strong IVs (|Z|>4): %.1f%%\n", prop_strong_ivs * 100))
  cat(sprintf("  UHP evidence: %s\n", uhp_evidence))
  cat(sprintf("  CHP evidence: %s (ratio SD=%.3f)\n", chp_evidence, ratio_sd))
  cat(sprintf("  Null variants: %.1f%%\n", prop_null * 100))
  
  # ✅ 修复：改进的组件选择逻辑
  if (J < 50) {
    recommended_comps <- 3
    reason <- "Small sample size - use simplified model"
  } else if (!chp_evidence && !uhp_evidence) {
    recommended_comps <- 3
    reason <- "No evidence of pleiotropy"
  } else if (chp_evidence && !uhp_evidence) {
    # ✅ 修复：有CHP证据时应该用足够的组件来区分
    if (J < 100) {
      recommended_comps <- 3
      reason <- "CHP evidence but small sample"
    } else {
      recommended_comps <- 4
      reason <- "CHP evidence - can distinguish valid vs CHP IVs"
    }
  } else if (!chp_evidence && uhp_evidence) {
    recommended_comps <- 4
    reason <- "UHP evidence - need separate UHP component"
  } else if (chp_evidence && uhp_evidence) {
    # 两种多效性都存在
    if (J < 100) {
      recommended_comps <- 4
      reason <- "Both pleiotropy types but moderate sample"
    } else if (prop_strong_ivs > 0.3) {
      recommended_comps <- 6
      reason <- "Both pleiotropy types with many strong IVs - use full model"
    } else {
      recommended_comps <- 4
      reason <- "Both pleiotropy types"
    }
  } else {
    recommended_comps <- 4
    reason <- "Default balanced model"
  }
  
  # 确保不超过最大组件数
  recommended_comps <- min(recommended_comps, max_components)
  
  cat(sprintf("\nRecommended: %d components (%s)\n", recommended_comps, reason))
  
  return(list(
    n_components = recommended_comps,
    features = list(
      prop_strong_ivs = prop_strong_ivs,
      uhp_evidence = uhp_evidence,
      chp_evidence = chp_evidence,
      prop_null = prop_null,
      ratio_sd = ratio_sd
    ),
    reason = reason
  ))
}

################################################################################
# 自适应阈值（保持不变）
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
                                         n_components = 6) {
  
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
  cat(sprintf("  ① X-strong & Y-sig:  %3d (%.1f%%) [Causal or Pleiotropy?]\n", 
              n_quad1, 100*n_quad1/J))
  cat(sprintf("  ② X-strong & Y-weak: %3d (%.1f%%) [Clean Valid IVs!]\n", 
              n_quad2, 100*n_quad2/J))
  cat(sprintf("  ③ X-weak & Y-sig:    %3d (%.1f%%) [UHP]\n", 
              n_quad3, 100*n_quad3/J))
  cat(sprintf("  ④ X-weak & Y-weak:   %3d (%.1f%%) [Null]\n", 
              n_quad4, 100*n_quad4/J))
  
  # 3. 分布比较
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
  
  # 4. MR-Egger检测多效性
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
  
  # 5. 根据组件数设计alpha_pi
  if (n_components == 3) {
    alpha_pi <- rep(1, 3)
    comp_names <- c("Valid", "CHP", "Null")
  } else if (n_components == 4) {
    alpha_pi <- rep(1, 4)
    comp_names <- c("Valid", "UHP", "CHP", "Null")
  } else {
    alpha_pi <- rep(1, 6)
    comp_names <- c("Valid", "Valid+UHP", "CHP", "CHP+UHP", "UHP", "Null")
  }
  
  cat(sprintf("\nDirichlet heuristics for %d components:\n", n_components))
  
  # 规则1: Null
  prop_null <- n_quad4 / J
  if (prop_null > 0.2) {
    if (n_components == 3) {
      alpha_pi[3] <- alpha_pi[3] + 3 * (prop_null / 0.2)
    } else if (n_components == 4) {
      alpha_pi[4] <- alpha_pi[4] + 3 * (prop_null / 0.2)
    } else {
      alpha_pi[6] <- alpha_pi[6] + 3 * (prop_null / 0.2)
    }
    cat(sprintf("  [1] Null %.1f%% → α_null += %.2f\n", 100*prop_null, 3*(prop_null/0.2)))
  }
  
  # 规则2: UHP
  prop_uhp <- n_quad3 / J
  if (prop_uhp > 0.05) {
    if (n_components == 4) {
      alpha_pi[4] <- alpha_pi[4] + 2 * (prop_uhp / 0.05)
    } else if (n_components == 6) {
      alpha_pi[5] <- alpha_pi[5] + 2 * (prop_uhp / 0.05)
    }
    cat(sprintf("  [2] UHP %.1f%% → α_uhp += %.2f\n", 100*prop_uhp, 2*(prop_uhp/0.05)))
  }
  
  # 规则3: X强Y弱
  prop_valid_clean <- n_quad2 / J
  if (prop_valid_clean > 0.1) {
    alpha_pi[1] <- alpha_pi[1] + 5 * (prop_valid_clean / 0.1)
    cat(sprintf("  [3] Clean Valid IVs %.1f%% → α₁ += %.2f [Strong!]\n", 
                100*prop_valid_clean, 5*(prop_valid_clean/0.1)))
  }
  
  # 规则4: X强Y强
  prop_ambiguous <- n_quad1 / J
  if (prop_ambiguous > 0.1) {
    if (pleiotropy_detected) {
      if (n_components == 3) {
        alpha_pi[2] <- alpha_pi[2] + 3 * (prop_ambiguous / 0.1)
      } else if (n_components == 4) {
        alpha_pi[2] <- alpha_pi[2] + 3 * (prop_ambiguous / 0.1)
        alpha_pi[3] <- alpha_pi[3] + 3 * (prop_ambiguous / 0.1)
      } else {
        alpha_pi[3] <- alpha_pi[3] + 3 * (prop_ambiguous / 0.1)
        alpha_pi[4] <- alpha_pi[4] + 1.5 * (prop_ambiguous / 0.1)
      }
      cat(sprintf("  [4] X-strong Y-strong %.1f%% + Pleiotropy → α_chp += %.2f\n", 
                  100*prop_ambiguous, 3*(prop_ambiguous/0.1)))
    } else {
      if (n_components == 6) {
        alpha_pi[1] <- alpha_pi[1] + 3 * (prop_ambiguous / 0.1)
        alpha_pi[2] <- alpha_pi[2] + 1 * (prop_ambiguous / 0.1)
      } else if (n_components == 4) {
        alpha_pi[2] <- alpha_pi[2] + 3 * (prop_ambiguous / 0.1)
      } else {
        alpha_pi[1] <- alpha_pi[1] + 3 * (prop_ambiguous / 0.1)
      }
      cat(sprintf("  [4] X-strong Y-strong %.1f%%, no pleiotropy → α_valid += %.2f\n", 
                  100*prop_ambiguous, 3*(prop_ambiguous/0.1)))
    }
  }
  
  # 规则5-7（保持不变）
  if (p_ratio > 10 && n_quad2 > n_quad1) {
    alpha_pi[1] <- alpha_pi[1] + 2
    cat(sprintf("  [5] Y much weaker (ratio=%.1f) → α₁ += 2\n", p_ratio))
  }
  
  if (p_ratio < 0.5 && n_quad3 > 0.1 * J) {
    if (n_components == 4) {
      alpha_pi[2] <- alpha_pi[2] + 2
    } else if (n_components == 6) {
      alpha_pi[5] <- alpha_pi[5] + 2
    }
    cat(sprintf("  [6] Y stronger (ratio=%.2f) [Caution!] → α_uhp += 2\n", p_ratio))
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
  
  cat(sprintf("\nFinal alpha_pi for %d components:\n", n_components))
  for (i in 1:n_components) {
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

################################################################################
# 其他先验（保持不变）
################################################################################

compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL) {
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
}

################################################################################
# ✅ 改进：收敛性诊断 - 添加divergence检查
################################################################################

check_convergence <- function(fit, n_chains = 8, iter = 3000, warmup = 1500, 
                              n_components = 6) {
  cat("\n===== Convergence Diagnostics =====\n")
  
  summary_fit <- summary(fit)$summary
  
  # 包括pi参数
  key_params <- c("theta", "beta2", "sigma_x_sq", "sigma_y_sq", "sigma_tilde_c_sq",
                  paste0("pi[", 1:n_components, "]"))
  key_params <- key_params[key_params %in% rownames(summary_fit)]
  
  rhat_vals <- summary_fit[key_params, "Rhat"]
  n_eff_vals <- summary_fit[key_params, "n_eff"]
  
  issues <- character(0)
  
  # ✅ 检查Rhat
  if (any(is.na(rhat_vals))) {
    issues <- c(issues, "Rhat contains NA")
  }
  if (any(rhat_vals > 1.1, na.rm = TRUE)) {
    bad_params <- names(which(rhat_vals > 1.1))
    issues <- c(issues, sprintf("Rhat > 1.1: %s", paste(bad_params, collapse=", ")))
  }
  
  # ✅ 检查有效样本量
  if (any(n_eff_vals < 100, na.rm = TRUE)) {
    bad_params <- names(which(n_eff_vals < 100))
    issues <- c(issues, sprintf("ESS < 100: %s", paste(bad_params, collapse=", ")))
  }
  
  # ✅ 新增：检查有效样本量比例
  n_total <- (iter - warmup) * n_chains
  ess_ratios <- n_eff_vals / n_total
  min_ess_ratio <- min(ess_ratios, na.rm = TRUE)
  
  if (any(ess_ratios < 0.1, na.rm = TRUE)) {
    bad_params <- names(which(ess_ratios < 0.1))
    issues <- c(issues, sprintf("ESS/Total < 0.1: %s", paste(bad_params, collapse=", ")))
  }
  
  # ✅ 新增：检查divergent transitions
  sampler_params <- get_sampler_params(fit, inc_warmup = FALSE)
  divergences <- sapply(sampler_params, function(x) sum(x[, "divergent__"]))
  total_divergences <- sum(divergences)
  
  if (total_divergences > 0) {
    issues <- c(issues, sprintf("%d divergent transitions", total_divergences))
  }
  
  # ✅ 新增：检查树深度
  max_treedepth <- sapply(sampler_params, function(x) max(x[, "treedepth__"]))
  if (any(max_treedepth >= 12)) {
    issues <- c(issues, "Maximum tree depth reached (may need longer warmup)")
  }
  
  converged <- length(issues) == 0
  
  # 打印诊断结果
  cat(sprintf("\nParameter diagnostics:\n"))
  cat(sprintf("  Rhat range: [%.4f, %.4f]\n", 
              min(rhat_vals, na.rm = TRUE), max(rhat_vals, na.rm = TRUE)))
  cat(sprintf("  ESS range: [%.0f, %.0f]\n", 
              min(n_eff_vals, na.rm = TRUE), max(n_eff_vals, na.rm = TRUE)))
  cat(sprintf("  Min ESS ratio: %.3f\n", min_ess_ratio))
  
  cat(sprintf("\nSampler diagnostics:\n"))
  cat(sprintf("  Divergent transitions: %d\n", total_divergences))
  cat(sprintf("  Max tree depth: %d\n", max(max_treedepth)))
  
  if (!converged) {
    cat("\n[WARNING] Convergence issues detected:\n")
    for (issue in issues) {
      cat(sprintf("  - %s\n", issue))
    }
    
    if (total_divergences > 0) {
      cat("\nRecommendations for divergences:\n")
      cat("  - Increase adapt_delta to 0.99\n")
      cat("  - Check for prior-data conflict\n")
      cat("  - Consider reparameterization\n")
    }
    
    if (min_ess_ratio < 0.1) {
      cat("\nRecommendations for low ESS:\n")
      cat("  - Increase number of iterations\n")
      cat("  - Check for multimodality\n")
      cat("  - Thin the samples if autocorrelation is high\n")
    }
  } else {
    cat("\n[OK] All diagnostics passed\n")
  }
  
  return(list(
    converged = converged,
    issues = issues,
    divergences = total_divergences,
    min_ess_ratio = min_ess_ratio,
    max_treedepth = max(max_treedepth)
  ))
}

################################################################################
# ✅ 改进：初始值设置
################################################################################

get_initial_values <- function(beta_X, beta_Y, se_X, se_Y, priors, 
                               n_chains = 8, n_components = 6) {
  
  valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & se_X > 0 & se_Y > 0
  
  # 计算IVW估计作为theta的初始值
  if (sum(valid_idx) >= 5) {
    weights <- 1 / (se_Y[valid_idx]^2)
    theta_ivw <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / 
                 sum(weights * beta_X[valid_idx]^2)
    if (!is.finite(theta_ivw)) theta_ivw <- 0
    else theta_ivw <- max(min(theta_ivw, 2), -2)
  } else { 
    theta_ivw <- 0 
  }
  
  # ✅ 改进：尝试使用MR-Egger斜率作为theta初始值
  theta_egger <- theta_ivw  # 默认使用IVW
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
    # ✅ 改进：为theta使用Egger估计，为beta2使用IVW估计（可能受CHP影响）
    # 添加链特异性扰动以帮助探索参数空间
    theta_init <- theta_egger + rnorm(1, 0, 0.15)
    beta2_init <- theta_ivw + rnorm(1, 0, 0.3)  # beta2可能偏离theta更多
    
    # 确保初始值不太极端
    theta_init <- max(min(theta_init, 3), -3)
    beta2_init <- max(min(beta2_init, 3), -3)
    
    list(
      theta_raw = theta_init / priors$sigma_theta_c,
      beta2_raw = beta2_init / priors$sigma_theta_c,
      sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
      sigma_y_sq = abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2)),
      sigma_tilde_c_sq = abs(priors$b_tilde_c / priors$a_tilde_c * rlnorm(1, 0, 0.3)),
      pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi))
    )
  })
  
  return(init_list)
}

################################################################################
# ✅ 改进：主分析函数 - 添加参数验证
################################################################################

run_adaptive_mr_analysis <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0, 
                                    p_X = NULL, p_Y = NULL,
                                    pval_threshold_X = NULL,
                                    pval_threshold_Y = NULL,
                                    prior_strength = 1.0,
                                    n_chains = 8, iter = 3000, warmup = 1500,
                                    force_components = NULL) {
  
  cat("==================================================\n")
  cat("Adaptive MR Analysis with Component Selection\n")
  cat("==================================================\n\n")
  
  # ✅ 新增：参数验证
  cat("Step 0: Input validation...\n")
  
  # 检查长度一致性
  stopifnot("beta_X and beta_Y must have same length" = 
            length(beta_X) == length(beta_Y))
  stopifnot("beta_X and se_X must have same length" = 
            length(beta_X) == length(se_X))
  stopifnot("beta_X and se_Y must have same length" = 
            length(beta_X) == length(se_Y))
  
  # 检查标准误为正
  stopifnot("All se_X must be positive" = all(se_X > 0))
  stopifnot("All se_Y must be positive" = all(se_Y > 0))
  
  # 检查rho_e范围
  stopifnot("rho_e must be in [-1, 1]" = abs(rho_e) <= 1)
  
  # 检查prior_strength为正
  stopifnot("prior_strength must be positive" = prior_strength > 0)
  
  # 检查样本量
  J <- length(beta_X)
  stopifnot("Need at least 10 SNPs" = J >= 10)
  
  # 检查缺失值
  if (any(is.na(beta_X)) || any(is.na(beta_Y))) {
    stop("Input data contains NA values in beta_X or beta_Y")
  }
  if (any(is.na(se_X)) || any(is.na(se_Y))) {
    stop("Input data contains NA values in se_X or se_Y")
  }
  
  # 检查极端值
  if (any(abs(beta_X) > 10) || any(abs(beta_Y) > 10)) {
    warning("Some effect sizes are very large (>10). Consider standardizing your data.")
  }
  
  # 检查MCMC参数
  stopifnot("iter must be > warmup" = iter > warmup)
  stopifnot("warmup must be positive" = warmup > 0)
  stopifnot("n_chains must be at least 2" = n_chains >= 2)
  
  cat("[OK] All input checks passed\n\n")
  
  # 第一步：选择最优组件数
  if (!is.null(force_components)) {
    n_comps <- force_components
    cat(sprintf("Using forced component number: %d\n", n_comps))
    comp_selection <- list(n_components = n_comps, 
                          features = list(), 
                          reason = "User-specified")
  } else {
    comp_selection <- select_optimal_components(beta_X, beta_Y, se_X, se_Y)
    n_comps <- comp_selection$n_components
    cat(sprintf("Selected %d components based on data characteristics\n", n_comps))
  }
  
  # 根据组件数选择模型
  if (n_comps == 3) {
    stan_model_code <- stan_model_3comp
    model_name <- "3-component"
  } else if (n_comps == 4) {
    stan_model_code <- stan_model_4comp
    model_name <- "4-component"
  } else {
    stan_model_code <- stan_model_6comp
    model_name <- "6-component"
  }
  
  cat(sprintf("\nStep 1: Computing priors for %s model...\n", model_name))
  
  # 智能Dirichlet先验
  dirichlet_info <- compute_smart_dirichlet_prior(
    beta_X, beta_Y, se_X, se_Y, p_X, p_Y,
    pval_threshold_X, pval_threshold_Y, prior_strength, n_comps
  )
  
  # 其他先验
  other_priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X)
  
  priors <- c(other_priors, list(alpha_pi = dirichlet_info$alpha_pi))
  
  cat(sprintf("\n  sigma(theta,beta2) = %.4f\n", priors$sigma_theta_c))
  cat(sprintf("  E[sigma^2_x] = %.6f\n", priors$b_x / priors$a_x))
  cat(sprintf("  E[sigma^2_y] = %.6f\n", priors$b_y / priors$a_y))
  cat(sprintf("  E[sigma^2_tilde_c] = %.6f\n", priors$b_tilde_c / priors$a_tilde_c))
  
  cat(sprintf("\nStep 2: MCMC estimation with %s model...\n", model_name))
  
  stan_data <- list(
    J = J, beta_X_hat = beta_X, beta_Y_hat = beta_Y,
    se_X = se_X, se_Y = se_Y, rho_e = rho_e,
    sigma_theta_c = priors$sigma_theta_c,
    a_x = priors$a_x, b_x = priors$b_x,
    a_y = priors$a_y, b_y = priors$b_y,
    a_tilde_c = priors$a_tilde_c, b_tilde_c = priors$b_tilde_c,
    alpha_pi = priors$alpha_pi
  )
  
  init_values <- get_initial_values(beta_X, beta_Y, se_X, se_Y, priors, n_chains, n_comps)
  
  fit <- stan(
    model_code = stan_model_code,
    data = stan_data,
    iter = iter, warmup = warmup, chains = n_chains,
    cores = min(n_chains, parallel::detectCores()),
    init = init_values,
    control = list(adapt_delta = 0.95, max_treedepth = 12),
    verbose = FALSE, refresh = 0
  )
  
  # ✅ 改进：使用增强的收敛诊断
  conv_result <- check_convergence(fit, n_chains, iter, warmup, n_comps)
  
  cat("\nStep 3: Extracting results...\n")
  
  # 提取后验样本
  all_samples <- extract(fit)
  theta_samples <- all_samples$theta
  beta2_samples <- all_samples$beta2
  
  if ("delta" %in% names(all_samples)) {
    delta_samples <- all_samples$delta
  } else {
    delta_samples <- beta2_samples - theta_samples
  }
  
  # theta推断
  theta_mean <- mean(theta_samples)
  theta_se <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  
  z_wald <- theta_mean / theta_se
  p_wald <- 2 * pnorm(-abs(z_wald))
  
  prob_positive <- mean(theta_samples > 0)
  prob_negative <- mean(theta_samples < 0)
  
  # beta2和delta推断
  beta2_mean <- mean(beta2_samples)
  beta2_ci <- quantile(beta2_samples, c(0.025, 0.975))
  
  delta_mean <- mean(delta_samples)
  delta_ci <- quantile(delta_samples, c(0.025, 0.975))
  
  # pi后验
  pi_samples <- all_samples$pi
  pi_mean <- colMeans(pi_samples)
  pi_sd <- apply(pi_samples, 2, sd)
  
  cat("\n==================================================\n")
  cat(sprintf("Causal Effect Inference (%s Model)\n", model_name))
  cat("==================================================\n")
  
  cat(sprintf("Causal effect (theta): %.4f (SE = %.4f)\n", theta_mean, theta_se))
  cat(sprintf("95%% CI: [%.4f, %.4f]\n", theta_ci[1], theta_ci[2]))
  cat(sprintf("\nWald test: Z = %.4f, P = %.4e %s\n", 
              z_wald, p_wald, ifelse(p_wald < 0.05, "***", "")))
  
  cat(sprintf("\nReparameterized effect (beta2): %.4f\n", beta2_mean))
  cat(sprintf("95%% CI: [%.4f, %.4f]\n", beta2_ci[1], beta2_ci[2]))
  
  cat(sprintf("\nConfounding bias (delta = beta2 - theta): %.4f\n", delta_mean))
  cat(sprintf("95%% CI: [%.4f, %.4f]\n", delta_ci[1], delta_ci[2]))
  
  # 解释delta
  if (delta_ci[1] > 0) {
    cat("  Interpretation: Significant POSITIVE confounding bias\n")
  } else if (delta_ci[2] < 0) {
    cat("  Interpretation: Significant NEGATIVE confounding bias\n")
  } else {
    cat("  Interpretation: No significant confounding bias detected\n")
  }
  
  cat(sprintf("\nPosterior probabilities for theta:\n"))
  cat(sprintf("  P(theta > 0) = %.4f\n", prob_positive))
  cat(sprintf("  P(theta < 0) = %.4f\n", prob_negative))
  
  causal_evidence <- (p_wald < 0.05)
  
  cat("\n==================================================\n")
  cat("Component Weights (Posterior Mean)\n")
  cat("==================================================\n")
  
  if (n_comps == 3) {
    comp_names <- c("Valid IV", "IV + CHP", "Null")
  } else if (n_comps == 4) {
    comp_names <- c("Valid IV", "IV + CHP", "UHP only", "Null")
  } else {
    comp_names <- c("Valid IV", "Valid+UHP", "IV+CHP", "IV+CHP+UHP", "UHP only", "Null")
  }
  
  for (i in 1:n_comps) {
    cat(sprintf("  %12s: %.3f (SD = %.3f)\n", 
                comp_names[i], pi_mean[i], pi_sd[i]))
  }
  
  cat("\n==================================================\n")
  cat("Conclusion\n")
  cat("==================================================\n")
  cat(sprintf("%s\n", ifelse(causal_evidence, 
                            "[+] Significant causal effect detected (P < 0.05)", 
                            "[-] No significant causal effect (P >= 0.05)")))
  
  # 检查方差约束
  if (n_comps %in% c(3, 4) && "tau2_sq" %in% names(all_samples)) {
    tau1_sq <- mean(all_samples$tau1_sq)
    tau2_sq <- mean(all_samples$tau2_sq)
    cat(sprintf("\nVariance constraint check:\n"))
    cat(sprintf("  tau1^2 (no CHP): %.6f\n", tau1_sq))
    cat(sprintf("  tau2^2 (with CHP): %.6f\n", tau2_sq))
    cat(sprintf("  tau2^2 > tau1^2: %s %s\n", 
                tau2_sq > tau1_sq,
                ifelse(tau2_sq > tau1_sq, "✓", "✗")))
  }
  
  return(list(
    fit = fit,
    priors = priors,
    dirichlet_info = dirichlet_info,
    convergence = conv_result,
    component_selection = comp_selection,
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
    beta2 = list(
      mean = beta2_mean,
      ci = beta2_ci,
      samples = beta2_samples
    ),
    delta = list(
      mean = delta_mean,
      ci = delta_ci,
      samples = delta_samples
    ),
    causal_evidence = causal_evidence,
    model_info = list(
      n_components = n_comps,
      model_name = model_name
    )
  ))
}

################################################################################
# 绘图函数（保持不变）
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
  hist(result$theta$samples, breaks = 50, col = "lightblue", border = "white",
       main = "theta Posterior", xlab = "theta", freq = FALSE)
  abline(v = result$theta$mean, col = "red", lwd = 2)
  abline(v = result$theta$ci, col = "red", lty = 2)
  abline(v = 0, col = "black", lty = 2)
  legend("topright", c("Mean", "95% CI", "Zero"), 
         col = c("red", "red", "black"), lty = c(1, 2, 2), lwd = c(2, 1, 1), cex = 0.7)
  
  # 3. ACF
  acf(result$theta$samples, main = "theta ACF", lag.max = 30)
  
  # 4. Density with shading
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
  
  # 6. Component weights
  n_comps <- result$model_info$n_components
  pi_prior <- result$priors$alpha_pi / sum(result$priors$alpha_pi)
  pi_post <- result$pi_posterior$mean
  
  if (n_comps == 3) {
    comp_names <- c("Valid", "CHP", "Null")
  } else if (n_comps == 4) {
    comp_names <- c("Valid", "CHP", "UHP", "Null")
  } else {
    comp_names <- c("Valid", "V+UHP", "CHP", "C+UHP", "UHP", "Null")
  }
  
  bp <- barplot(rbind(pi_prior, pi_post), beside = TRUE, names.arg = comp_names,
                col = c("lightgray", "steelblue"), 
                main = sprintf("Component Weights (%d Components)", n_comps),
                ylab = "Probability", las = 2, 
                ylim = c(0, max(c(pi_prior, pi_post)) * 1.2),
                legend.text = c("Prior", "Posterior"),
                args.legend = list(x = "topright", cex = 0.6, bty = "n"))
  
  par(mfrow = c(1, 1), mar = c(5, 4, 4, 2) + 0.1)
  
  cat("\n>>> Plotting completed\n")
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
# 运行示例分析
################################################################################

set.seed(12345)
sim_data <- simulate_mr_data(J = 150, theta_true = 0, delta_true = 1,
                            prop_valid = 0.1, prop_valid_uhp = 0.1,
                            prop_chp = 0.1, prop_chp_uhp = 0.1,
                            prop_uhp = 0.1, prop_null = 0.5)

cat(sprintf("True parameters: theta = %.3f, beta2 = %.3f, delta = %.3f\n\n", 
            sim_data$theta_true, sim_data$beta2_true, sim_data$delta_true))

# 使用自适应组件选择
result_adaptive <- run_adaptive_mr_analysis(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0,
  pval_threshold_X = NULL,
  pval_threshold_Y = NULL,
  prior_strength = 1.0,
  n_chains = 4,
  iter = 1000,
  warmup = 200,
  force_components = 4
)
cat("\n===== Adaptive Analysis Complete =====\n")

# 绘制诊断图
pdf("/home/yww/MR-MixBayes2/diagnostic_adaptive.pdf", width = 12, height = 8)
plot_theta_diagnostics(result_adaptive)
dev.off()