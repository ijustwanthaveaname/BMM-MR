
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
  matrix[2,2] V[3];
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
    matrix[2,2] V[3];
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

