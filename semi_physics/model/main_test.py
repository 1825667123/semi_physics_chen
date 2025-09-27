from tensorflow import keras
from model import *
from gendata import *
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.keras.backend as K
import tensorflow as tf
import math

# plt.switch_backend('agg')

########## 动态显存 ##########
gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
#############################

tot_train=3000
tot_dev=500
batch_size=10

########## 模型对比 ##########

model=BANet()
model.compile(optimizer=keras.optimizers.Adam(lr=1e-3),loss=['mse','mse'],loss_weights=[0.0,1.0])
model.load_weights('./model_train_best.hdf5')

# x=read_test_data('./Escty_fre1.dat',48,48)
x,y=read_dev_data(1)

true_y=y[0]

loss=model.evaluate(x,y)
print('model loss: ',loss[1])
pred_y=model.predict(x)

fig,ax=plt.subplots(1,3)

ax0=ax[0].matshow(true_y[0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
ax[0].set_title('true epsr')
ax[0].axis('off')

ax1=ax[1].matshow(pred_y[0][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
ax[1].set_title('preliminary epsr')
ax[1].axis('off')

ax2=ax[2].matshow(pred_y[1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
ax[2].set_title('final epsr')
ax[2].axis('off')

fig.colorbar(ax0,ax=[ax[0],ax[1],ax[2]])
fig.suptitle('model result')

plt.show()