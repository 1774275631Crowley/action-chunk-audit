"""Explicit user-approved final-retention policy, separate from insertion control targets."""
def final_retained_depth(config,params):
    overrides=config.get('dataset_collection',{}).get('final_retained_depth_by_shape_m',{})
    if not overrides:return float(params['required_depth_m'])
    assert set(overrides).issubset({'arc'}), 'Only arc final acceptance change is authorized'
    assert all(abs(float(v)-.01)<1e-12 for v in overrides.values()), 'Authorized arc threshold is10mm'
    return float(overrides.get(params['shape_family'],params['required_depth_m']))
