import pandas as pd
df = pd.read_csv('results/phase4a_job_cache.csv')
exh = df[df['stage'] == 'exhaustive']
opt = df[df['stage'] == 'exhaustive_optimum']

print("=== Exhaustive Sweeps Validation Noise & Metrics ===")
for ds in ['synthetic_interaction', 'ionosphere']:
    sub = exh[exh['dataset'] == ds]
    sub = sub[sub['cv_val_auc'] > 0]
    std_per_mask = sub.groupby('mask_int')['cv_val_auc'].std()
    mean_std = std_per_mask.mean()
    
    sub_opt = opt[opt['dataset'] == ds]
    corr = sub_opt['cv_val_auc'].corr(sub_opt['test_auc'])
    
    print(f"Dataset: {ds}")
    print(f"  Total mask evaluations: {len(sub)}")
    print(f"  Unique masks: {sub['mask_int'].nunique()}")
    print(f"  Seeds: {sub['seed'].unique().tolist()}")
    print(f"  Mean CV Val AUC cross-seed std: {mean_std:.4f}")
    print(f"  Min CV Val AUC: {sub['cv_val_auc'].min():.4f}, Max: {sub['cv_val_auc'].max():.4f}")
    print(f"  Optima Val-to-Test correlation: r = {corr:.4f}")
