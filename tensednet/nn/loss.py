def mse_loss(pred, target):
    # shapes must match, broadcasting here is how you get a silently wrong loss
    if pred.shape != target.shape:
        raise ValueError(f"pred {pred.shape} and target {target.shape} don't match")
    diff = pred - target
    return (diff * diff).mean()
