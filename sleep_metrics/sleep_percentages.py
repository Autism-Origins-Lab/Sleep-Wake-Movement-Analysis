import numpy as np

def calculate_sleep_percentages(sleep_stages_dt: np.ndarray):
    stage_counts = {}

    for stage in sleep_stages_dt:
        stage_counts[stage] = stage_counts.get(stage,0)+1

    stage_minutes = {
        stage: count * 0.5 
        for stage, count in stage_counts.items()
    }
    
    total_epochs = len(sleep_stages_dt)

    stage_percentages = {
        stage: (count / total_epochs) * 100 
        for stage, count in stage_counts.items()
    }

    return stage_counts, stage_percentages