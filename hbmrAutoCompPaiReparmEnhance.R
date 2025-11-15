################################################################################
# 方案B改进版：精准多效性约束 + 证据驱动的有序约束
################################################################################

library(rstan)
library(MASS)
library(mvtnorm)
library(matrixStats)
library(mclust)
library(loo)

rstan_options(auto_write = TRUE)
options(mc.cores = parallel::detectCores())

################################################################################
# 改进的Stan模型：精准多效性约束
################################################################################

# 6组件模型 + 精准约束
stan_model_6comp_precise <- "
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
  
  // 精准多效性证据
  int<lower=0,upper=1> has_uhp;
  int<lower=0,upper=1> has_chp;  
  real<lower=0> uhp_strength;
  real<lower=0> chp_strength;
  real<lower=0> delta_expected;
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
  real delta = beta2 - theta;
  
  // 组件特异性方差（用于约束）
  real sigma_valid = sqrt(theta * theta * sigma_x_sq + sigma_y_sq);
  real sigma_chp = sqrt(beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq);
  
  // ✅ 新增：打破对称性的约束变量
  real min_delta;
  real constrained_delta;
  
  if (has_chp == 1) {
    min_delta = delta_expected * 0.3;  // 有CHP证据时较强约束
  } else {
    min_delta = 0.02;  // 无证据时的保守约束
  }
  
  // 应用最小delta约束
  if (fabs(delta) < min_delta) {
    constrained_delta = (delta >= 0) ? min_delta : -min_delta;
  } else {
    constrained_delta = delta;
  }
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[6];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[6] log_lik_components;
  
  // 基础先验
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // ✅ 改进的精准多效性约束（有序约束核心）
  
  // 1. CHP证据存在时的强约束
  if (has_chp == 1) {
    real chp_weight = chp_strength;
    
    // 使用约束后的delta进行先验设置
    target += chp_weight * normal_lpdf(fabs(constrained_delta) | delta_expected, 0.08);
    
    // 强有序约束：CHP方差必须显著大于Valid方差
    real min_variance_ratio = 1.3;  // CHP方差至少比Valid大30%
    if (sigma_chp < sigma_valid * min_variance_ratio) {
      target += -10 * chp_weight * (sigma_valid * min_variance_ratio - sigma_chp);
    }
    
    // 额外的分离鼓励
    target += chp_weight * exponential_lpdf(fabs(constrained_delta) | 1.0/0.05);
  }
  
  // 2. UHP证据存在时的约束
  if (has_uhp == 1) {
    real uhp_weight = uhp_strength;
    
    // 鼓励UHP方差足够大
    target += uhp_weight * exponential_lpdf(sqrt(sigma_y_sq) | 12);
    
    // 鼓励UHP组件有合理权重
    real pi_uhp_total = pi[2] + pi[4] + pi[5];  // 所有包含UHP的组件
    target += uhp_weight * normal_lpdf(pi_uhp_total | 0.2, 0.1);
  }
  
  // 3. 通用保守约束（无论证据如何）- 防止双峰的核心
  
  // 防止方差参数坍塌
  target += exponential_lpdf(sqrt(sigma_tilde_c_sq) | 20);
  target += exponential_lpdf(sqrt(sigma_y_sq) | 15);
  
  // 温和但强制的delta约束：即使没有CHP证据，也防止完全相等
  if (has_chp == 0) {
    // 使用约束后的delta
    target += normal_lpdf(fabs(constrained_delta) | 0.03, 0.02);
    
    // 通用方差有序约束
    if (sigma_chp < sigma_valid * 1.15) {
      target += -5 * (sigma_valid * 1.15 - sigma_chp);
    }
  }
  
  // 4. 额外的防双峰约束
  real base_separation = 0.025 + 0.015 * sqrt(sigma_x_sq);
  target += exponential_lpdf(fabs(constrained_delta) | 1.0/base_separation);
  
  // 防止theta和beta2过度相关
  real theta_beta2_corr_penalty = -2 * (theta * beta2) / (theta * theta + beta2 * beta2 + 1e-6);
  target += 0.5 * theta_beta2_corr_penalty;
  
  // 组件协方差结构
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
    
    target += log_sum_exp(log(pi) + log_lik_components);
  }
}

generated quantities {
  vector[J] log_lik;
  vector[J] component_prob[6];
  real delta_final = delta;  // 导出原始delta
  real constrained_delta_final = constrained_delta;  // 导出约束后的delta
  
  {
    real epsilon = 1e-4;
    matrix[2,2] V[6];
    matrix[2,2] Sigma_obs;
    vector[2] beta_hat;
    vector[6] log_lik_components;
    vector[6] prob_components;
    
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
      
      prob_components = exp(log(pi) + log_lik_components - log_lik[j]);
      for (k in 1:6) {
        component_prob[k][j] = prob_components[k];
      }
    }
  }
}
"

# 4组件模型 + 精准约束
stan_model_4comp_precise <- "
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
  
  // 精准多效性证据
  int<lower=0,upper=1> has_uhp;
  int<lower=0,upper=1> has_chp;
  real<lower=0> uhp_strength;
  real<lower=0> chp_strength;
  real<lower=0> delta_expected;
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
  
  real sigma_valid = sqrt(theta * theta * sigma_x_sq + sigma_y_sq);
  real sigma_chp = sqrt(beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq);
  
  // ✅ 新增：有序约束变量
  real min_delta;
  real constrained_delta;
  
  if (has_chp == 1) {
    min_delta = delta_expected * 0.3;
  } else {
    min_delta = 0.02;
  }
  
  if (fabs(delta) < min_delta) {
    constrained_delta = (delta >= 0) ? min_delta : -min_delta;
  } else {
    constrained_delta = delta;
  }
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[4];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[4] log_lik_components;
  
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // ✅ 精准多效性约束（有序约束）
  if (has_chp == 1) {
    real chp_weight = chp_strength;
    target += chp_weight * normal_lpdf(fabs(constrained_delta) | delta_expected, 0.08);
    
    // 强方差有序约束
    real min_variance_ratio = 1.3;
    if (sigma_chp < sigma_valid * min_variance_ratio) {
      target += -10 * chp_weight * (sigma_valid * min_variance_ratio - sigma_chp);
    }
    
    target += chp_weight * exponential_lpdf(fabs(constrained_delta) | 1.0/0.05);
  }
  
  if (has_uhp == 1) {
    real uhp_weight = uhp_strength;
    target += uhp_weight * exponential_lpdf(sqrt(sigma_y_sq) | 12);
    target += uhp_weight * normal_lpdf(pi[3] | 0.15, 0.08);  // UHP组件
  }
  
  // 通用约束
  target += exponential_lpdf(sqrt(sigma_tilde_c_sq) | 20);
  target += exponential_lpdf(sqrt(sigma_y_sq) | 15);
  
  if (has_chp == 0) {
    target += normal_lpdf(fabs(constrained_delta) | 0.03, 0.02);
    
    if (sigma_chp < sigma_valid * 1.15) {
      target += -5 * (sigma_valid * 1.15 - sigma_chp);
    }
  }
  
  // 防双峰约束
  real base_separation = 0.025 + 0.015 * sqrt(sigma_x_sq);
  target += exponential_lpdf(fabs(constrained_delta) | 1.0/base_separation);
  
  real theta_beta2_corr_penalty = -2 * (theta * beta2) / (theta * theta + beta2 * beta2 + 1e-6);
  target += 0.5 * theta_beta2_corr_penalty;
  
  // 组件定义
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = beta2 * sigma_x_sq;
  V[2][2,1] = beta2 * sigma_x_sq;
  V[2][2,2] = beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq;
  
  V[3][1,1] = epsilon;
  V[3][1,2] = 0;
  V[3][2,1] = 0;
  V[3][2,2] = sigma_y_sq;
  
  V[4][1,1] = epsilon;
  V[4][1,2] = 0;
  V[4][2,1] = 0;
  V[4][2,2] = epsilon;
  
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
  real tau1_sq = sigma_y_sq;
  real tau2_sq = sigma_y_sq + sigma_tilde_c_sq;
  vector[J] log_lik;
  vector[J] component_prob[4];
  real delta_final = delta;
  real constrained_delta_final = constrained_delta;
  
  {
    real epsilon = 1e-4;
    matrix[2,2] V[4];
    matrix[2,2] Sigma_obs;
    vector[2] beta_hat;
    vector[4] log_lik_components;
    vector[4] prob_components;
    
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
    
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = beta2 * sigma_x_sq;
    V[2][2,1] = beta2 * sigma_x_sq;
    V[2][2,2] = beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq;
    
    V[3][1,1] = epsilon;
    V[3][1,2] = 0;
    V[3][2,1] = 0;
    V[3][2,2] = sigma_y_sq;
    
    V[4][1,1] = epsilon;
    V[4][1,2] = 0;
    V[4][2,1] = 0;
    V[4][2,2] = epsilon;
    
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
      
      log_lik[j] = log_sum_exp(log(pi) + log_lik_components);
      
      prob_components = exp(log(pi) + log_lik_components - log_lik[j]);
      for (k in 1:4) {
        component_prob[k][j] = prob_components[k];
      }
    }
  }
}
"

# 3组件模型 + 精准约束
stan_model_3comp_precise <- "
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
  
  // 多效性证据（简化版）
  int<lower=0,upper=1> has_chp;
  real<lower=0> chp_strength;
  real<lower=0> delta_expected;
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
  
  // ✅ 新增：3组件模型的有序约束
  real sigma_valid = sqrt(theta * theta * sigma_x_sq + sigma_y_sq);
  real sigma_chp = sqrt(beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq);
  
  real min_delta;
  real constrained_delta;
  
  if (has_chp == 1) {
    min_delta = delta_expected * 0.4;  // 3组件模型使用更强的约束
  } else {
    min_delta = 0.025;
  }
  
  if (fabs(delta) < min_delta) {
    constrained_delta = (delta >= 0) ? min_delta : -min_delta;
  } else {
    constrained_delta = delta;
  }
}

model {
  real epsilon = 1e-4;
  matrix[2,2] V[3];
  matrix[2,2] Sigma_obs;
  vector[2] beta_hat;
  vector[3] log_lik_components;
  
  theta_raw ~ std_normal();
  beta2_raw ~ std_normal();
  sigma_x_sq ~ inv_gamma(a_x, b_x);
  sigma_y_sq ~ inv_gamma(a_y, b_y);
  sigma_tilde_c_sq ~ inv_gamma(a_tilde_c, b_tilde_c);
  pi ~ dirichlet(alpha_pi);
  
  // ✅ 简化约束（3组件主要关注CHP）- 但加强有序约束
  if (has_chp == 1) {
    real chp_weight = chp_strength;
    target += chp_weight * normal_lpdf(fabs(constrained_delta) | delta_expected, 0.08);
    
    // 3组件模型的强方差约束
    real min_variance_ratio = 1.4;
    if (sigma_chp < sigma_valid * min_variance_ratio) {
      target += -15 * chp_weight * (sigma_valid * min_variance_ratio - sigma_chp);
    }
    
    target += chp_weight * exponential_lpdf(fabs(constrained_delta) | 1.0/0.06);
  }
  
  // 通用约束
  target += exponential_lpdf(sqrt(sigma_tilde_c_sq) | 20);
  target += exponential_lpdf(sqrt(sigma_y_sq) | 15);
  
  if (has_chp == 0) {
    target += normal_lpdf(fabs(constrained_delta) | 0.035, 0.025);
    
    if (sigma_chp < sigma_valid * 1.2) {
      target += -8 * (sigma_valid * 1.2 - sigma_chp);
    }
  }
  
  // 3组件模型的防双峰约束
  real base_separation = 0.03 + 0.02 * sqrt(sigma_x_sq);
  target += exponential_lpdf(fabs(constrained_delta) | 1.0/base_separation);
  
  real theta_beta2_corr_penalty = -3 * (theta * beta2) / (theta * theta + beta2 * beta2 + 1e-6);
  target += 0.5 * theta_beta2_corr_penalty;
  
  // 组件定义
  V[1][1,1] = sigma_x_sq;
  V[1][1,2] = theta * sigma_x_sq;
  V[1][2,1] = theta * sigma_x_sq;
  V[1][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
  
  V[2][1,1] = sigma_x_sq;
  V[2][1,2] = beta2 * sigma_x_sq;
  V[2][2,1] = beta2 * sigma_x_sq;
  V[2][2,2] = beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq;
  
  V[3][1,1] = epsilon;
  V[3][1,2] = 0;
  V[3][2,1] = 0;
  V[3][2,2] = epsilon;
  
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
  real tau1_sq = sigma_y_sq;
  real tau2_sq = sigma_y_sq + sigma_tilde_c_sq;
  vector[J] log_lik;
  real delta_final = delta;
  real constrained_delta_final = constrained_delta;
  
  {
    real epsilon = 1e-4;
    matrix[2,2] V[3];
    matrix[2,2] Sigma_obs;
    vector[2] beta_hat;
    vector[3] log_lik_components;
    
    V[1][1,1] = sigma_x_sq;
    V[1][1,2] = theta * sigma_x_sq;
    V[1][2,1] = theta * sigma_x_sq;
    V[1][2,2] = theta * theta * sigma_x_sq + sigma_y_sq;
    
    V[2][1,1] = sigma_x_sq;
    V[2][1,2] = beta2 * sigma_x_sq;
    V[2][2,1] = beta2 * sigma_x_sq;
    V[2][2,2] = beta2 * beta2 * sigma_x_sq + sigma_y_sq + sigma_tilde_c_sq;
    
    V[3][1,1] = epsilon;
    V[3][1,2] = 0;
    V[3][2,1] = 0;
    V[3][2,2] = epsilon;
    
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
# 精准多效性检测函数（核心改进）
################################################################################

detect_pleiotropy_evidence <- function(beta_X, beta_Y, se_X, se_Y) {
  strong_snps <- which(abs(beta_X/se_X) > 4)
  
  cat("\n===== 精准多效性检测 =====\n")
  
  # 1. UHP证据检测 (MR-Egger截距)
  uhp_evidence <- list(detected = FALSE, strength = 0, intercept = 0)
  if (length(strong_snps) >= 10) {
    weights <- 1 / se_Y[strong_snps]^2
    tryCatch({
      egger_fit <- lm(beta_Y[strong_snps] ~ beta_X[strong_snps], weights = weights)
      egger_intercept <- coef(egger_fit)[1]
      se_intercept <- summary(egger_fit)$coefficients[1,2]
      egger_z <- abs(egger_intercept / se_intercept)
      
      uhp_evidence$detected <- (egger_z > 1.96)
      uhp_evidence$strength <- min(egger_z / 1.96, 3)  # 标准化强度 [0, 3]
      uhp_evidence$intercept <- egger_intercept
      
      cat(sprintf("UHP检测: Z=%.3f, 强度=%.2f, %s\n", 
                  egger_z, uhp_evidence$strength,
                  ifelse(uhp_evidence$detected, "检测到", "未检测到")))
    }, error = function(e) {
      cat("UHP检测: 计算失败\n")
    })
  } else {
    cat("UHP检测: 强工具变量不足\n")
  }
  
  # 2. CHP证据检测 (Ratio异质性和模式)
  chp_evidence <- list(detected = FALSE, strength = 0, delta_expected = 0.05)
  
  if (length(strong_snps) >= 8) {
    ratios <- beta_Y[strong_snps] / beta_X[strong_snps]
    valid_ratios <- ratios[is.finite(ratios)]
    
    if (length(valid_ratios) >= 5) {
      # 基于Cochran's Q的异质性检验
      weights <- 1 / se_Y[strong_snps]^2
      ivw_fit <- lm(beta_Y[strong_snps] ~ 0 + beta_X[strong_snps], weights = weights)
      residuals <- residuals(ivw_fit)
      q_stat <- sum(weights * residuals^2)
      df <- length(strong_snps) - 1
      q_pval <- pchisq(q_stat, df = df, lower.tail = FALSE)
      
      # Ratio的离散程度
      ratio_sd <- sd(valid_ratios)
      ratio_iqr <- IQR(valid_ratios)
      
      # CHP的综合证据
      chp_detected <- (q_pval < 0.05) && (ratio_sd > 0.08)
      chp_strength <- min((1 - q_pval) * (ratio_sd / 0.1), 2)
      
      # 基于数据特征的delta预期
      delta_expected <- 0.05
      if (chp_detected) {
        # 使用稳健统计量估计delta大小
        robust_range <- diff(quantile(valid_ratios, c(0.25, 0.75)))
        delta_expected <- max(0.05, robust_range * 0.6)
      }
      
      chp_evidence$detected <- chp_detected
      chp_evidence$strength <- chp_strength
      chp_evidence$delta_expected <- delta_expected
      chp_evidence$ratio_sd <- ratio_sd
      chp_evidence$q_pval <- q_pval
      
      cat(sprintf("CHP检测: Q-pval=%.3e, ratio_SD=%.3f, 强度=%.2f, %s\n",
                  q_pval, ratio_sd, chp_evidence$strength,
                  ifelse(chp_evidence$detected, "检测到", "未检测到")))
      cat(sprintf("预期delta: %.3f\n", delta_expected))
    }
  } else {
    cat("CHP检测: 强工具变量不足\n")
  }
  
  return(list(
    uhp_evidence = uhp_evidence,
    chp_evidence = chp_evidence
  ))
}

################################################################################
# 自适应组件选择（改进版）
################################################################################

select_optimal_components <- function(beta_X, beta_Y, se_X, se_Y, 
                                     max_components = 6,
                                     ratio_sd_threshold = 0.5,
                                     prop_null_threshold = 0.2) {
  
  cat("\n=== 自适应组件选择 ===\n")
  
  J <- length(beta_X)
  z_scores_X <- beta_X / se_X
  z_scores_Y <- beta_Y / se_Y
  
  prop_strong_ivs <- mean(abs(z_scores_X) > 4)
  
  # 精准多效性检测
  pleiotropy_info <- detect_pleiotropy_evidence(beta_X, beta_Y, se_X, se_Y)
  uhp_detected <- pleiotropy_info$uhp_evidence$detected
  chp_detected <- pleiotropy_info$chp_evidence$detected
  
  prop_null <- mean(abs(z_scores_X) < 2 & abs(z_scores_Y) < 2)
  
  cat(sprintf("数据特征 (J=%d):\n", J))
  cat(sprintf("  强工具变量: %.1f%%\n", prop_strong_ivs * 100))
  cat(sprintf("  UHP证据: %s\n", ifelse(uhp_detected, "是", "否")))
  cat(sprintf("  CHP证据: %s\n", ifelse(chp_detected, "是", "否")))
  cat(sprintf("  无效变异: %.1f%%\n", prop_null * 100))
  
  # 决策逻辑（基于精准证据）
  if (J < 50) {
    recommended_comps <- 3
    reason <- "小样本 - 使用简化模型"
  } else if (!chp_detected && !uhp_detected) {
    recommended_comps <- 3
    reason <- "无多效性证据"
  } else if (chp_detected && !uhp_detected) {
    if (J < 100) {
      recommended_comps <- 3
      reason <- "有CHP证据但样本较小"
    } else {
      recommended_comps <- 4
      reason <- "有CHP证据 - 使用4组件模型"
    }
  } else if (!chp_detected && uhp_detected) {
    recommended_comps <- 4
    reason <- "有UHP证据 - 需要单独UHP组件"
  } else if (chp_detected && uhp_detected) {
    if (J < 100) {
      recommended_comps <- 4
      reason <- "两种多效性但样本适中"
    } else if (prop_strong_ivs > 0.3 && J > 150) {
      recommended_comps <- 6
      reason <- "两种多效性且工具变量充足 - 完整模型"
    } else {
      recommended_comps <- 4
      reason <- "两种多效性"
    }
  } else {
    recommended_comps <- 4
    reason <- "默认平衡模型"
  }
  
  recommended_comps <- min(recommended_comps, max_components)
  
  cat(sprintf("\n✓ 推荐: %d 组件\n", recommended_comps))
  cat(sprintf("  原因: %s\n", reason))
  
  return(list(
    n_components = recommended_comps,
    pleiotropy_info = pleiotropy_info,
    features = list(
      prop_strong_ivs = prop_strong_ivs,
      uhp_detected = uhp_detected,
      chp_detected = chp_detected,
      prop_null = prop_null
    ),
    reason = reason
  ))
}

################################################################################
# 改进的先验设置（保持不变）
################################################################################

compute_empirical_priors <- function(beta_X, beta_Y, se_X, se_Y, p_X = NULL) {
  J <- length(beta_X)
  if (is.null(p_X)) p_X <- 2 * pnorm(-abs(beta_X / se_X))
  
  thresholds <- determine_adaptive_thresholds(p_X, 2*pnorm(-abs(beta_Y/se_Y)))
  S_liberal <- which(p_X < thresholds$thresh_X_strong)
  
  # theta和beta2的先验
  if (length(S_liberal) >= 5) {
    gamma_max <- max(abs(beta_Y[S_liberal] / beta_X[S_liberal]), na.rm = TRUE)
    sigma_theta_c <- min(gamma_max / 1.96, 2)
  } else { 
    sigma_theta_c <- 1 
  }
  
  # sigma_x_sq先验
  S_strong <- S_liberal
  if (length(S_strong) >= 3) {
    sigma_x_sq_hat <- max(var(beta_X[S_strong]) - mean(se_X[S_strong]^2), 1e-6)
    a_x <- 3; b_x <- 2 * sigma_x_sq_hat
  } else { 
    a_x <- 2; b_x <- 0.1 
  }
  
  # sigma_y_sq先验（改进：使用加权残差）
  if (length(S_strong) >= 5) {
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
        # 使用中位数残差平方作为更稳健的估计
        sigma_y_hat <- sqrt(max(median(residuals^2), 1e-6))
        a_y <- 2.5
        b_y <- 1.5 * sigma_y_hat^2
      } else { 
        a_y <- 2
        b_y <- 0.01  # 更小的默认值
      }
    }, error = function(e) { 
      a_y <<- 2; b_y <<- 0.01
    })
  } else { 
    a_y <- 2; b_y <- 0.01
  }
  
  # ✅ 改进：sigma_tilde_c_sq先验（更保守的估计）
  if (length(S_strong) >= 5) {
    ratios <- beta_Y[S_strong] / beta_X[S_strong]
    if (all(is.finite(ratios))) {
      ratio_sd <- sd(ratios, na.rm = TRUE)
      median_ratio <- median(ratios, na.rm = TRUE)
      
      # 识别潜在CHP变异
      outlier_threshold <- 2 * ratio_sd
      chp_candidates <- which(abs(ratios - median_ratio) > outlier_threshold)
      
      if (length(chp_candidates) >= 3) {
        # 使用中位数作为beta2的粗估计
        beta2_est <- median(ratios[chp_candidates], na.rm = TRUE)
        
        # 计算这些变异的"额外"方差
        chp_residuals <- beta_Y[S_strong[chp_candidates]] - 
                         beta2_est * beta_X[S_strong[chp_candidates]]
        
        # 减去观测误差后的残差方差
        sigma_tilde_c_sq_hat <- max(
          median(chp_residuals^2) - median(se_Y[S_strong[chp_candidates]]^2),
          1e-6
        )
        
        a_tilde_c <- 2.5
        b_tilde_c <- 1.5 * sigma_tilde_c_sq_hat
        
        # ✅ 确保先验期望大于sigma_y
        expected_sigma_tilde_c_sq <- b_tilde_c / (a_tilde_c - 1)
        expected_sigma_y_sq <- b_y / (a_y - 1)
        
        if (expected_sigma_tilde_c_sq < expected_sigma_y_sq * 1.2) {
          b_tilde_c <- (a_tilde_c - 1) * expected_sigma_y_sq * 1.5
        }
      } else {
        a_tilde_c <- 2
        b_tilde_c <- max(0.02, b_y * 1.5)  # 至少是sigma_y的1.5倍
      }
    } else {
      a_tilde_c <- 2
      b_tilde_c <- 0.02
    }
  } else {
    a_tilde_c <- 2
    b_tilde_c <- 0.02
  }
  
  cat("\n===== Empirical Priors (with constraints) =====\n")
  cat(sprintf("  sigma(theta,beta2): %.4f\n", sigma_theta_c))
  cat(sprintf("  E[σ²_x]:      %.6f\n", b_x / a_x))
  cat(sprintf("  E[σ²_y]:      %.6f\n", b_y / a_y))
  cat(sprintf("  E[σ²_tilde_c]: %.6f\n", b_tilde_c / a_tilde_c))
  cat(sprintf("  Ratio E[σ²_c]/E[σ²_y]: %.2f\n", 
              (b_tilde_c/a_tilde_c) / (b_y/a_y)))
  
  return(list(
    sigma_theta_c = sigma_theta_c, 
    a_x = a_x, b_x = b_x, 
    a_y = a_y, b_y = b_y,
    a_tilde_c = a_tilde_c, b_tilde_c = b_tilde_c
  ))
}

determine_adaptive_thresholds <- function(p_X, p_Y, 
                                         user_pval_threshold_X = NULL,
                                         user_pval_threshold_Y = NULL) {
  
  cat("\n===== Adaptive Threshold Determination =====\n")
  
  if (!is.null(user_pval_threshold_X)) {
    thresh_X_strong <- user_pval_threshold_X
  } else {
    gwas_thresholds <- c(5e-8, 1e-5, 1e-4, 1e-3, 0.01, 0.05)
    n_below <- sapply(gwas_thresholds, function(t) sum(p_X < t))
    valid_thresholds <- gwas_thresholds[n_below >= 5]
    
    if (length(valid_thresholds) > 0) {
      thresh_X_strong <- valid_thresholds[1]
    } else {
      thresh_X_strong <- quantile(p_X, 0.2)
    }
  }
  
  thresh_Y_sig <- ifelse(!is.null(user_pval_threshold_Y), user_pval_threshold_Y, 0.05)
  thresh_weak <- 0.05
  
  return(list(
    thresh_X_strong = thresh_X_strong,
    thresh_Y_sig = thresh_Y_sig,
    thresh_weak = thresh_weak
  ))
}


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
  cat(sprintf("  ① X-strong & Y-sig:  %3d (%.1f%%)\n", n_quad1, 100*n_quad1/J))
  cat(sprintf("  ② X-strong & Y-weak: %3d (%.1f%%) [Cleanest!]\n", n_quad2, 100*n_quad2/J))
  cat(sprintf("  ③ X-weak & Y-sig:    %3d (%.1f%%)\n", n_quad3, 100*n_quad3/J))
  cat(sprintf("  ④ X-weak & Y-weak:   %3d (%.1f%%)\n", n_quad4, 100*n_quad4/J))
  
  # MR-Egger检测
  X_strong_idx <- which(X_strong)
  pleiotropy_detected <- FALSE
  
  if (length(X_strong_idx) >= 5) {
    weights <- 1 / (se_Y[X_strong_idx]^2)
    X_mat <- cbind(1, beta_X[X_strong_idx])
    W <- diag(weights)
    tryCatch({
      coef_egger <- solve(t(X_mat) %*% W %*% X_mat) %*% t(X_mat) %*% W %*% beta_Y[X_strong_idx]
      residuals <- beta_Y[X_strong_idx] - X_mat %*% coef_egger
      mse <- sum(weights * residuals^2) / (length(X_strong_idx) - 2)
      var_coef <- mse * solve(t(X_mat) %*% W %*% X_mat)
      se_intercept <- sqrt(var_coef[1, 1])
      z_intercept <- abs(coef_egger[1] / se_intercept)
      pleiotropy_detected <- (z_intercept > 1.96)
      
      cat(sprintf("\nMR-Egger: Z=%.2f → Pleiotropy %s\n", 
                  z_intercept, ifelse(pleiotropy_detected, "DETECTED", "not detected")))
    }, error = function(e) {})
  }
  
  # 根据组件数初始化
  if (n_components == 3) {
    alpha_pi <- rep(1, 3)
    comp_names <- c("Valid", "CHP", "Null")
  } else if (n_components == 4) {
    alpha_pi <- rep(1, 4)
    comp_names <- c("Valid", "CHP", "UHP", "Null")
  } else {
    alpha_pi <- rep(1, 6)
    comp_names <- c("Valid", "Valid+UHP", "CHP", "CHP+UHP", "UHP", "Null")
  }
  
  cat(sprintf("\nHeuristics:\n"))
  
  # 应用规则
  if (n_quad4 > 0.2 * J) {
    idx_null <- ifelse(n_components == 3, 3, ifelse(n_components == 4, 4, 6))
    alpha_pi[idx_null] <- alpha_pi[idx_null] + 3 * (n_quad4/(0.2*J))
    cat(sprintf("  [1] Null %.1f%% → boost\n", 100*n_quad4/J))
  }
  
  if (n_quad3 > 0.05 * J && n_components >= 4) {
    idx_uhp <- ifelse(n_components == 4, 3, 5)
    alpha_pi[idx_uhp] <- alpha_pi[idx_uhp] + 2 * (n_quad3/(0.05*J))
    cat(sprintf("  [2] UHP %.1f%% → boost\n", 100*n_quad3/J))
  }
  
  if (n_quad2 > 0.1 * J) {
    alpha_pi[1] <- alpha_pi[1] + 5 * (n_quad2/(0.1*J))
    cat(sprintf("  [3] Clean IVs %.1f%% → strong boost\n", 100*n_quad2/J))
  }
  
  if (n_quad1 > 0.1 * J) {
    if (pleiotropy_detected && n_components >= 3) {
      idx_chp <- ifelse(n_components == 3, 2, ifelse(n_components == 4, 2, 3))
      alpha_pi[idx_chp] <- alpha_pi[idx_chp] + 3 * (n_quad1/(0.1*J))
      if (n_components == 6) {
        alpha_pi[4] <- alpha_pi[4] + 1.5 * (n_quad1/(0.1*J))
      }
    } else {
      alpha_pi[1] <- alpha_pi[1] + 3 * (n_quad1/(0.1*J))
      if (n_components == 6) {
        alpha_pi[2] <- alpha_pi[2] + 1 * (n_quad1/(0.1*J))
      }
    }
  }
  
  if (J < 50) {
    alpha_pi <- alpha_pi * 2
  } else if (J > 500) {
    alpha_pi <- alpha_pi * 0.5
  }
  
  alpha_pi <- alpha_pi * prior_strength
  alpha_pi <- pmax(alpha_pi, 0.5)
  
  cat(sprintf("\nFinal Dirichlet:\n"))
  for (i in 1:n_components) {
    cat(sprintf("  %10s: α=%.2f → E[π]=%.3f\n", 
                comp_names[i], alpha_pi[i], alpha_pi[i]/sum(alpha_pi)))
  }
  
  return(list(
    alpha_pi = alpha_pi,
    pleiotropy_detected = pleiotropy_detected
  ))
}

################################################################################
# 初始值设置（改进版）
################################################################################

get_initial_values <- function(beta_X, beta_Y, se_X, se_Y, priors, 
                               pleiotropy_info, n_chains = 8, n_components = 6) {
  
  valid_idx <- is.finite(beta_X) & is.finite(beta_Y) & se_X > 0 & se_Y > 0
  
  # IVW估计
  if (sum(valid_idx) >= 5) {
    weights <- 1 / (se_Y[valid_idx]^2)
    theta_ivw <- sum(weights * beta_Y[valid_idx] * beta_X[valid_idx]) / 
                 sum(weights * beta_X[valid_idx]^2)
    theta_ivw <- max(min(theta_ivw, 2), -2)
  } else {
    theta_ivw <- 0
  }
  
  # Egger估计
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
    }, error = function(e) {})
  }
  
  init_list <- lapply(1:n_chains, function(chain_id) {
    # 基于多效性证据的智能初始值
    if (pleiotropy_info$chp_evidence$detected) {
      # 有CHP证据时，鼓励theta和beta2分离
      theta_init <- theta_egger + rnorm(1, 0, 0.1)
      beta2_init <- theta_ivw + rnorm(1, 0, pleiotropy_info$chp_evidence$delta_expected * 0.5)
    } else {
      # 无CHP证据时，让theta和beta2相近
      theta_init <- theta_egger + rnorm(1, 0, 0.05)
      beta2_init <- theta_init + rnorm(1, 0, 0.02)
    }
    
    theta_init <- max(min(theta_init, 3), -3)
    beta2_init <- max(min(beta2_init, 3), -3)
    
    # 基于多效性证据的方差初始值
    sigma_y_init <- abs(priors$b_y / priors$a_y * rlnorm(1, 0, 0.2))
    sigma_c_init <- abs(priors$b_tilde_c / priors$a_tilde_c * rlnorm(1, 0, 0.3))
    
    # 如果有CHP证据，确保sigma_tilde_c足够大
    if (pleiotropy_info$chp_evidence$detected && sigma_c_init < sigma_y_init * 1.2) {
      sigma_c_init <- sigma_y_init * (1.2 + runif(1, 0, 0.5))
    }
    
    list(
      theta_raw = theta_init / priors$sigma_theta_c,
      beta2_raw = beta2_init / priors$sigma_theta_c,
      sigma_x_sq = abs(priors$b_x / priors$a_x * rlnorm(1, 0, 0.2)),
      sigma_y_sq = sigma_y_init,
      sigma_tilde_c_sq = sigma_c_init,
      pi = as.numeric(MCMCpack::rdirichlet(1, priors$alpha_pi))
    )
  })
  
  return(init_list)
}

################################################################################
# 主分析函数（改进版）
################################################################################

run_mr_analysis_precise <- function(beta_X, beta_Y, se_X, se_Y, rho_e = 0,
                                   p_X = NULL, p_Y = NULL,
                                   pval_threshold_X = NULL,
                                   pval_threshold_Y = NULL,
                                   prior_strength = 1.0,
                                   n_chains = 8, iter = 4000, warmup = 2000,
                                   force_components = NULL,
                                   run_diagnostics = TRUE) {
  
  cat("==================================================\n")
  cat("MR-MIX改进版: 精准多效性约束 + 证据驱动\n")
  cat("==================================================\n\n")
  
  # 验证
  cat("步骤0: 数据验证...\n")
  stopifnot(length(beta_X) == length(beta_Y))
  stopifnot(all(se_X > 0) && all(se_Y > 0))
  stopifnot(abs(rho_e) <= 1)
  
  J <- length(beta_X)
  stopifnot(J >= 10)
  
  if (any(is.na(beta_X)) || any(is.na(beta_Y))) {
    stop("检测到NA值")
  }
  
  cat("[✓] 验证通过\n\n")
  
  # 组件选择（包含精准多效性检测）
  if (!is.null(force_components)) {
    n_comps <- force_components
    comp_selection <- list(n_components = n_comps, pleiotropy_info = list())
    # 即使强制组件，也进行多效性检测用于约束
    pleiotropy_info <- detect_pleiotropy_evidence(beta_X, beta_Y, se_X, se_Y)
    comp_selection$pleiotropy_info <- pleiotropy_info
  } else {
    comp_selection <- select_optimal_components(beta_X, beta_Y, se_X, se_Y)
    n_comps <- comp_selection$n_components
    pleiotropy_info <- comp_selection$pleiotropy_info
  }
  
  # 选择模型
  if (n_comps == 3) {
    stan_code <- stan_model_3comp_precise
    model_name <- "3组件模型 (精准约束)"
  } else if (n_comps == 4) {
    stan_code <- stan_model_4comp_precise
    model_name <- "4组件模型 (精准约束)"
  } else {
    stan_code <- stan_model_6comp_precise
    model_name <- "6组件模型 (精准约束)"
  }
  
  cat(sprintf("\n步骤1: 为 %s 计算先验...\n", model_name))
  
  # 先验计算
  empirical_priors <- compute_empirical_priors(beta_X, beta_Y, se_X, se_Y, p_X)
  dirichlet_info <- compute_smart_dirichlet_prior(
    beta_X, beta_Y, se_X, se_Y, p_X, p_Y,
    pval_threshold_X, pval_threshold_Y, prior_strength, n_comps
  )
  
  priors <- c(empirical_priors, dirichlet_info)
  
  cat(sprintf("\n步骤2: MCMC采样...\n"))
  
  # Stan数据（包含精准多效性证据）
  stan_data <- list(
    J = J, 
    beta_X_hat = beta_X, 
    beta_Y_hat = beta_Y,
    se_X = se_X, 
    se_Y = se_Y, 
    rho_e = rho_e,
    sigma_theta_c = priors$sigma_theta_c,
    a_x = priors$a_x, b_x = priors$b_x,
    a_y = priors$a_y, b_y = priors$b_y,
    a_tilde_c = priors$a_tilde_c, b_tilde_c = priors$b_tilde_c,
    alpha_pi = priors$alpha_pi,
    
    # 精准多效性证据
    has_uhp = as.integer(pleiotropy_info$uhp_evidence$detected),
    has_chp = as.integer(pleiotropy_info$chp_evidence$detected),
    uhp_strength = pleiotropy_info$uhp_evidence$strength,
    chp_strength = pleiotropy_info$chp_evidence$strength,
    delta_expected = pleiotropy_info$chp_evidence$delta_expected
  )
  
  # 基于多效性证据的智能初始值
  init_values <- get_initial_values(beta_X, beta_Y, se_X, se_Y, priors, 
                                   pleiotropy_info, n_chains, n_comps)
  
  # 拟合
  fit <- stan(
    model_code = stan_code,
    data = stan_data,
    iter = iter, warmup = warmup, chains = n_chains,
    cores = min(n_chains, parallel::detectCores()),
    init = init_values,
    control = list(adapt_delta = 0.96, max_treedepth = 12),
    verbose = FALSE, refresh = 0
  )
  
  # 收敛诊断（使用您原有的函数）
  conv_result <- check_convergence(fit, n_chains, iter, warmup, n_comps)
  
  cat("\n步骤3: 提取结果...\n")
  
  # 结果提取（使用您原有的代码结构）
  all_samples <- extract(fit)
  theta_samples <- all_samples$theta
  pi_samples <- all_samples$pi
  
  theta_mean <- mean(theta_samples)
  theta_se <- sd(theta_samples)
  theta_ci <- quantile(theta_samples, c(0.025, 0.975))
  z_wald <- theta_mean / theta_se
  p_wald <- 2 * pnorm(-abs(z_wald))
  prob_positive <- mean(theta_samples > 0)
  
  # Delta
  beta2_samples <- all_samples$beta2
  delta_samples <- all_samples$delta
  
  beta2_mean <- mean(beta2_samples)
  beta2_ci <- quantile(beta2_samples, c(0.025, 0.975))
  delta_mean <- mean(delta_samples)
  delta_ci <- quantile(delta_samples, c(0.025, 0.975))
  
  # Pi
  pi_mean <- colMeans(pi_samples)
  pi_sd <- apply(pi_samples, 2, sd)
  
  # 打印结果
  cat("\n==================================================\n")
  cat(sprintf("结果: %s\n", model_name))
  cat("==================================================\n\n")
  
  cat(sprintf("因果效应 (theta):\n"))
  cat(sprintf("  %.4f (标准误=%.4f)\n", theta_mean, theta_se))
  cat(sprintf("  95%% 置信区间: [%.4f, %.4f]\n", theta_ci[1], theta_ci[2]))
  cat(sprintf("  Z=%.3f, P=%.2e %s\n", z_wald, p_wald,
              ifelse(p_wald < 0.001, "***", ifelse(p_wald < 0.01, "**",
                    ifelse(p_wald < 0.05, "*", "")))))
  
  cat(sprintf("\n混杂分析:\n"))
  cat(sprintf("  beta2: %.4f [%.4f, %.4f]\n", beta2_mean, beta2_ci[1], beta2_ci[2]))
  cat(sprintf("  delta: %.4f [%.4f, %.4f]\n", delta_mean, delta_ci[1], delta_ci[2]))
  
  if (delta_ci[1] > 0) {
    cat("  → 正向混杂\n")
  } else if (delta_ci[2] < 0) {
    cat("  → 负向混杂\n")
  } else {
    cat("  → 无显著混杂\n")
  }
  
  cat(sprintf("\n组件权重:\n"))
  comp_names <- if (n_comps == 3) {
    c("有效", "CHP", "无效")
  } else if (n_comps == 4) {
    c("有效", "CHP", "UHP", "无效")
  } else {
    c("有效", "有效+UHP", "CHP", "CHP+UHP", "UHP", "无效")
  }
  
  for (i in 1:n_comps) {
    cat(sprintf("  %8s: %.3f\n", comp_names[i], pi_mean[i]))
  }
  
  # 构建返回对象
  result <- list(
    fit = fit,
    priors = priors,
    component_selection = comp_selection,
    convergence = conv_result,
    pi_posterior = list(mean = pi_mean, sd = pi_sd),
    theta = list(
      mean = theta_mean, se = theta_se, ci = theta_ci,
      z = z_wald, p_value = p_wald,
      prob_positive = prob_positive,
      samples = theta_samples
    ),
    beta2 = list(mean = beta2_mean, ci = beta2_ci, samples = beta2_samples),
    delta = list(mean = delta_mean, ci = delta_ci, samples = delta_samples),
    model_info = list(n_components = n_comps, model_name = model_name),
    pleiotropy_info = pleiotropy_info
  )
  
  # 诊断
  if (run_diagnostics) {
    cat("\n")
    result$identifiability <- check_identifiability(result)
  }
  
  cat("\n==================================================\n")
  cat("分析完成!\n")
  cat("==================================================\n")
  
  return(result)
}

################################################################################
# 收敛诊断和可识别性诊断（保持原样）
################################################################################

check_convergence <- function(fit, n_chains, iter, warmup, n_components) {
  
  cat("\n===== Enhanced Convergence Diagnostics =====\n")
  
  summary_fit <- summary(fit)$summary
  
  key_params <- c("theta", "beta2", "delta", "sigma_x_sq", "sigma_y_sq", "sigma_tilde_c_sq",
                  paste0("pi[", 1:n_components, "]"))
  key_params <- key_params[key_params %in% rownames(summary_fit)]
  
  rhat_vals <- summary_fit[key_params, "Rhat"]
  n_eff_vals <- summary_fit[key_params, "n_eff"]
  n_total <- (iter - warmup) * n_chains
  ess_ratios <- n_eff_vals / n_total
  
  sampler_params <- get_sampler_params(fit, inc_warmup = FALSE)
  divergences <- sapply(sampler_params, function(x) sum(x[, "divergent__"]))
  total_divergences <- sum(divergences)
  
  max_treedepth <- sapply(sampler_params, function(x) max(x[, "treedepth__"]))
  
  issues <- character(0)
  
  if (any(rhat_vals > 1.1, na.rm = TRUE)) {
    bad <- names(which(rhat_vals > 1.1))
    issues <- c(issues, sprintf("Rhat > 1.1: %s", paste(bad, collapse=", ")))
  }
  
  if (any(ess_ratios < 0.1, na.rm = TRUE)) {
    bad <- names(which(ess_ratios < 0.1))
    issues <- c(issues, sprintf("ESS/Total < 0.1: %s", paste(bad, collapse=", ")))
  }
  
  if (total_divergences > 0) {
    issues <- c(issues, sprintf("%d divergent transitions", total_divergences))
  }
  
  if (any(max_treedepth >= 12)) {
    issues <- c(issues, "Max tree depth reached")
  }
  
  converged <- (length(issues) == 0)
  
  cat(sprintf("\nDiagnostics:\n"))
  cat(sprintf("  Rhat: [%.4f, %.4f]\n", min(rhat_vals, na.rm=T), max(rhat_vals, na.rm=T)))
  cat(sprintf("  ESS: [%.0f, %.0f]\n", min(n_eff_vals, na.rm=T), max(n_eff_vals, na.rm=T)))
  cat(sprintf("  ESS ratio: %.3f\n", min(ess_ratios, na.rm=T)))
  cat(sprintf("  Divergences: %d\n", total_divergences))
  
  if (converged) {
    cat("\n✓ All checks passed\n")
  } else {
    cat("\n✗ Issues:\n")
    for (issue in issues) cat(sprintf("  - %s\n", issue))
    
    if (total_divergences > 0) {
      cat("\nRecommendations:\n")
      cat("  • Increase adapt_delta to 0.99\n")
      cat("  • Check prior-data conflict\n")
    }
  }
  
  return(list(
    converged = converged,
    issues = issues,
    divergences = total_divergences,
    min_ess_ratio = min(ess_ratios, na.rm=TRUE)
  ))
}

################################################################################
# 可识别性诊断
################################################################################

check_identifiability <- function(result) {
  
  cat("\n===== Identifiability Diagnostics =====\n")
  
  n_comps <- result$model_info$n_components
  issues <- character(0)
  
  # 1. Theta估计质量
  theta_sd <- sd(result$theta$samples)
  theta_rsd <- theta_sd / max(abs(result$theta$mean), 0.01)
  
  cat(sprintf("\n1. Theta quality:\n"))
  cat(sprintf("   Mean: %.4f, SD: %.4f, RSD: %.2f%%\n", 
              result$theta$mean, theta_sd, theta_rsd * 100))
  
  if (theta_rsd > 0.5) {
    issues <- c(issues, "High theta uncertainty (RSD > 50%)")
    cat("   ⚠ Poorly identified\n")
  } else {
    cat("   ✓ Well identified\n")
  }
  
  # 2. Delta分析
  if (!is.null(result$delta)) {
    delta_mean <- result$delta$mean
    delta_sd <- sd(result$delta$samples)
    
    cat(sprintf("\n2. Confounding (delta):\n"))
    cat(sprintf("   Mean: %.4f, SD: %.4f\n", delta_mean, delta_sd))
    
    theta_beta2_cor <- cor(result$theta$samples, result$beta2$samples)
    cat(sprintf("   Cor(theta, beta2): %.3f\n", theta_beta2_cor))
    
    if (abs(theta_beta2_cor) > 0.95) {
      issues <- c(issues, "Theta-beta2 highly correlated")
      cat("   ⚠ Weak separation\n")
    }
    
    if (result$delta$ci[1] < 0 && result$delta$ci[2] > 0) {
      cat("   ℹ Delta not significant\n")
    } else {
      cat("   ✓ Significant confounding\n")
    }
  }
  
  # 3. 方差参数
  cat(sprintf("\n3. Variance parameters:\n"))
  
  all_samples <- extract(result$fit)
  sigma_y_sq <- mean(all_samples$sigma_y_sq)
  sigma_c_sq <- mean(all_samples$sigma_tilde_c_sq)
  
  cat(sprintf("   σ²_y: %.6f\n", sigma_y_sq))
  cat(sprintf("   σ²_c̃: %.6f\n", sigma_c_sq))
  cat(sprintf("   Ratio: %.2f\n", sigma_c_sq / sigma_y_sq))
  
  # ✅ 检查有序约束
  prop_ordered <- mean(all_samples$sigma_tilde_c_sq > all_samples$sigma_y_sq)
  cat(sprintf("   P(σ²_c̃ > σ²_y): %.3f\n", prop_ordered))
  
  if (prop_ordered < 0.7) {
    issues <- c(issues, "Variance ordering weakly satisfied")
    cat("   ⚠ Constraint not well satisfied\n")
  } else {
    cat("   ✓ Ordering constraint satisfied\n")
  }
  
  if (sigma_c_sq < 1e-5) {
    issues <- c(issues, "CHP variance collapsed")
    cat("   ⚠ σ²_c̃ ≈ 0\n")
  }
  
  # 4. 组件权重
  cat(sprintf("\n4. Component weights:\n"))
  pi_mean <- result$pi_posterior$mean
  
  comp_names <- if (n_comps == 3) {
    c("Valid", "CHP", "Null")
  } else if (n_comps == 4) {
    c("Valid", "CHP", "UHP", "Null")
  } else {
    c("Valid", "V+UHP", "CHP", "C+UHP", "UHP", "Null")
  }
  
  for (i in 1:n_comps) {
    cat(sprintf("   π[%s]: %.3f\n", comp_names[i], pi_mean[i]))
  }
  
  # 关键检查
  if (n_comps == 3) {
    pi_valid_total <- pi_mean[1]
  } else if (n_comps == 4) {
    pi_valid_total <- pi_mean[1]
  } else {
    pi_valid_total <- pi_mean[1] + pi_mean[2]
  }
  
  if (pi_valid_total < 0.1) {
    issues <- c(issues, "Very few valid IVs (<10%)")
    cat("   ⚠ CRITICAL: Theta may be biased\n")
  } else if (pi_valid_total < 0.2) {
    issues <- c(issues, "Few valid IVs (<20%)")
    cat("   ⚠ Limited valid IVs\n")
  } else {
    cat("   ✓ Sufficient valid IVs\n")
  }
  
  # 5. 整体评估
  cat(sprintf("\n5. Overall:\n"))
  if (length(issues) == 0) {
    cat("   ✓✓✓ Well identified\n")
    status <- "GOOD"
  } else if (length(issues) <= 2) {
    cat("   ⚠ Minor issues\n")
    status <- "ACCEPTABLE"
  } else {
    cat("   ✗✗✗ Serious issues\n")
    status <- "POOR"
  }
  
  return(list(
    status = status,
    issues = issues,
    pi_valid_total = pi_valid_total
  ))
}

################################################################################
# 可视化（保持原样）
################################################################################

plot_theta_diagnostics <- function(result) {
  
  fit <- result$fit
  samples_array <- extract(fit, permuted = FALSE)
  n_chains <- dim(samples_array)[2]
  colors_chain <- rainbow(n_chains)
  
  # 2行3列布局
  par(mfrow = c(2, 3), mar = c(4, 4, 2, 1))
  
  # 1. Trace plot for theta
  plot(1, type = "n", 
       xlim = c(0, dim(samples_array)[1]), 
       ylim = range(samples_array[,,"theta"]),
       main = "theta Trace", xlab = "Iteration", ylab = "theta")
  for (chain in 1:n_chains) {
    lines(samples_array[, chain, "theta"], col = colors_chain[chain], lwd = 0.5)
  }
  abline(h = result$theta$mean, col = "red", lwd = 2)
  legend("topright", "Mean", col = "red", lty = 1, lwd = 2, cex = 0.7)
  
  # 2. Posterior distribution for theta
  hist(result$theta$samples, breaks = 50, col = "lightblue", border = "white",
       main = "theta Posterior", xlab = "theta", freq = FALSE)
  abline(v = result$theta$mean, col = "red", lwd = 2)
  abline(v = result$theta$ci, col = "red", lty = 2)
  abline(v = 0, col = "black", lty = 2)
  legend("topright", c("Mean", "95% CI", "Zero"), 
         col = c("red", "red", "black"), lty = c(1, 2, 2), lwd = c(2, 1, 1), cex = 0.7)
  
  # 3. ACF for theta
  acf(result$theta$samples, main = "theta ACF", lag.max = 30)
  
  # 4. Posterior density for theta with probability shading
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
  
  # 5. Running mean for theta
  running_mean <- cumsum(result$theta$samples) / seq_along(result$theta$samples)
  plot(running_mean, type = "l", main = "theta Running Mean", 
       xlab = "Iteration", ylab = "Running Mean", col = "blue", lwd = 1.5)
  abline(h = result$theta$mean, col = "red", lwd = 2, lty = 2)
  
  # 6. Dirichlet Prior vs Posterior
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
# 模拟数据（保持原样）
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
  tilde_c <- rnorm(J, 0, 0.015)
  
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
    beta_X = beta_X_obs, beta_Y = beta_Y_obs,
    se_X = se_X, se_Y = se_Y,
    components_true = components,
    theta_true = theta_true,
    beta2_true = beta2_true,
    delta_true = delta_true
  ))
}

################################################################################
# 运行示例
################################################################################

cat("\n╔════════════════════════════════════════════════════╗\n")
cat("║  HBMR改进版: 精准多效性约束 + 证据驱动        ║\n")
cat("╚════════════════════════════════════════════════════╝\n\n")

set.seed(12345)
sim_data <- simulate_mr_data(J = 200, theta_true = -1, delta_true = 1,
                            prop_valid = 0.1, prop_valid_uhp = 0.1,
                            prop_chp = 0.1, prop_chp_uhp = 0.1,
                            prop_uhp = 0.1, prop_null = 0.5)


cat(sprintf("真实值: theta=%.3f, beta2=%.3f, delta=%.3f\n\n",
            sim_data$theta_true, sim_data$beta2_true, sim_data$delta_true))

# 使用改进版分析
result <- run_mr_analysis_precise(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0,
  n_chains = 4,
  iter = 3000,
  warmup = 1000,
  run_diagnostics = TRUE
)

# 保存诊断图
pdf("/home/yww/MR-MixBayes2/diagnostic_adaptive.pdf", width = 15, height = 12)
plot_theta_diagnostics(result)
dev.off()

cat("\n✓ 诊断图已保存至 /home/yww/MR-MixBayes2/diagnostic_adaptive.pdf\n")