import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
#from scipy.stats import gaussian_kde
import os
import numpy as np 
#import seaborn as sns
from scipy.interpolate import griddata
import matplotlib.colors as colors
from matplotlib.ticker import LogLocator
import matplotlib as mpl
from scipy.optimize import curve_fit
#from scipy.optimize import differential_evolution
from pysr import PySRRegressor


csvfile = pd.read_csv("data.csv")
#csvfile = csvfile[csvfile['t_depot'] == 0.0 ]
from sklearn.preprocessing import StandardScaler

labels = csvfile['deltaV'].values
features = csvfile.drop(['v1'],axis=1).drop(['v2'],axis=1).drop(['deltaV'],axis=1).drop(['t_client'],axis=1).drop(['t_depot'],axis=1).drop(["sol_num"],axis=1).values
features = StandardScaler().fit_transform(features)
labels = labels/labels.max()

model = PySRRegressor(
    niterations=50,
    unary_operators=["sin", "cos", "abs", "sign", "exp", "log","tan","tanh","sinh","cosh","exp"],
    binary_operators=["+", "-", "*", "/"],
    elementwise_loss="HuberLoss(0.000001)",
    maxsize = 20,
    batching = True

)

model.fit(features,labels,variable_names = ['tof', 'x_ser', 'y_ser', 'z_ser', 'x_cl', 'y_cl',
                     'z_cl', 'vx_depot', 'vy_depot', 'vz_depot', 'vx_client',
                    'vy_client', 'vz_client'])


for i, eqn in model.equations_.iterrows():
    y_eq = model.predict(features, index=i)
    plt.scatter(labels, y_eq, alpha=0.4)


plt.plot([labels.min(), labels.max()], [labels.min(), labels.max()], 'r--')
plt.xlabel("True y")
plt.ylabel("Predicted y")
plt.title("Predicted vs True for Top PySR Equations")
plt.show()
