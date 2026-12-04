
import numpy as np
import scipy.interpolate

# reference: https://github.com/iantangc/ContrastiveLearningHAR/tree/main
# reference: https://github.com/uchidalab/time_series_augmentation 


def time_warp(X, sigma=0.2, knot=4):
    x = np.transpose(X, (0, 2, 1))
    orig_steps = np.arange(x.shape[1])
    
    random_warps = np.random.normal(loc=1.0, scale=sigma, size=(x.shape[0], knot+2, x.shape[2]))
    warp_steps = (np.ones((x.shape[2],1))*(np.linspace(0, x.shape[1]-1., num=knot+2))).T
    
    ret = np.zeros_like(x)
    for i, pat in enumerate(x):
        for dim in range(x.shape[2]):
            #time_warp = CubicSpline(warp_steps[:,dim], warp_steps[:,dim] * random_warps[i,:,dim])(orig_steps)
            time_warp = get_cubic_spline_interpolation(orig_steps, warp_steps[:,dim], warp_steps[:,dim] * random_warps[i,:,dim])
            scale = (x.shape[1]-1)/time_warp[-1]
            ret[i,:,dim] = np.interp(orig_steps, np.clip(scale*time_warp, 0, x.shape[1]-1), pat[:,dim]).T
    
    X_transformed = np.transpose(ret, (0, 2, 1))
    
    return X_transformed

def get_cubic_spline_interpolation(x_eval, x_data, y_data):
    """
    Get values for the cubic spline interpolation
    """
    cubic_spline = scipy.interpolate.CubicSpline(x_data, y_data)
    return cubic_spline(x_eval)
