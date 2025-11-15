################################################################################
# MR Model Comparison - cmdstanr加速版示例运行脚本
################################################################################

# 加载脚本
source("/home/yww/MR-MixBayes2/hbmr43comp_cmdstanr.R")
Sys.setenv(TBB_CXX_TYPE = "gcc")
################################################################################
# 示例 1: 基本使用 - 先编译模型，然后运行分析
################################################################################

cat("\n========================================\n")
cat("Example 1: Basic Usage\n")
cat("========================================\n\n")

# 步骤1：一次性编译模型（可重复使用）
# cat("Step 1: Compiling Stan models (one-time cost)...\n")
# compiled_models <- compile_stan_models()


# 步骤2：生成模拟数据
cat("\nStep 2: Generating simulated data...\n")
set.seed(12345)
sim_data <- simulate_mr_data(
  J = 20, 
  theta_true = 1, 
  delta_true = 0.2,
  prop_valid = 0.1, 
  prop_valid_uhp = 0.2,
  prop_chp = 0, 
  prop_chp_uhp = 0.4,
  prop_uhp = 0, 
  prop_null = 0.3
)

# 步骤3：运行分析（使用预编译的模型）
cat("\nStep 3: Running MR model comparison...\n")
results <- run_mr_model_comparison(
  beta_X = sim_data$beta_X,
  beta_Y = sim_data$beta_Y,
  se_X = sim_data$se_X,
  se_Y = sim_data$se_Y,
  rho_e = 0,
  n_chains = 4,
  iter = 1000,
  warmup = 200,
  significance_level = 0.05,
  use_parallel = TRUE,  # 启用并行
  compiled_models = compiled_models  # 使用预编译的模型
)

# res.mrcue <- MRCUEIndep(sim_data$beta_X, sim_data$beta_Y, sim_data$se_X, sim_data$se_Y, rho = 0)
