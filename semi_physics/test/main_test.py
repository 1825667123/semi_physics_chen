from tensorflow import keras
import model1 as m1
import model2 as m2
from gendata import *
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.keras.backend as K
import tensorflow as tf
import math

plt.switch_backend('agg')

########## 动态显存 ##########
gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
#############################

tot_train=3000
tot_dev=500
batch_size=10

########## 模型对比 ##########

model1=m1.BANet()
model1.compile(optimizer=keras.optimizers.Adam(lr=1e-3),loss=['mse','mse'],loss_weights=[0.0,1.0])
model2=m2.BANet()
model2.compile(optimizer=keras.optimizers.Adam(lr=1e-3),loss=['mse','mse'],loss_weights=[0.0,1.0])

index=np.random.choice(tot_dev,1)
print(index)
for e in [2.0]:
    for snr in [10,20,30]:
        x,x_addnoise,y=read_dev_data(1,e,[index],snr)
        true_y=y[0]

        loss1_list=[]
        loss2_list=[]
        pred_y1_list=[]
        pred_y2_list=[]

        for num in [50,100,200,500,1000]:

            model1.load_weights('../model/model_train_best1_%d.hdf5'%num)

            # loss1=model1.evaluate(x,y)
            pred_y1=model1.predict(x_addnoise)
            loss1=np.linalg.norm(pred_y1[1][0,:,:,0]-true_y[0,:,:,0])/np.linalg.norm(true_y[0,:,:,0])

            model2.load_weights('../model/model_train_best2_%d.hdf5'%num)

            # loss2=model2.evaluate(x,y)
            pred_y2=model2.predict(x_addnoise)
            loss2=np.linalg.norm(pred_y2[1][0,:,:,0]-true_y[0,:,:,0])/np.linalg.norm(true_y[0,:,:,0])

            loss1_list.append(loss1)
            loss2_list.append(loss2)
            pred_y1_list.append(pred_y1)
            pred_y2_list.append(pred_y2)


        fig,ax=plt.subplots(2,5)

        ax0=ax[0][0].matshow(pred_y1_list[0][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0][0].set_title(str(loss1_list[0]))
        ax[0][0].axis('off')

        with open('../result/m1_50_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[0][1][0,i,j,0])+'\n')

        ax1=ax[0][1].matshow(pred_y1_list[1][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0][1].set_title(str(loss1_list[1]))
        ax[0][1].axis('off')

        with open('../result/m1_100_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[1][1][0,i,j,0])+'\n')

        ax2=ax[0][2].matshow(pred_y1_list[2][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0][2].set_title(str(loss1_list[2]))
        ax[0][2].axis('off')

        with open('../result/m1_200_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[2][1][0,i,j,0])+'\n')

        ax3=ax[0][3].matshow(pred_y1_list[3][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0][3].set_title(str(loss1_list[3]))
        ax[0][3].axis('off')

        with open('../result/m1_500_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[3][1][0,i,j,0])+'\n')

        ax4=ax[0][4].matshow(pred_y1_list[4][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0][4].set_title(str(loss1_list[4]))
        ax[0][4].axis('off')

        with open('../result/m1_1000_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[4][1][0,i,j,0])+'\n')

        ax5=ax[1][0].matshow(pred_y2_list[0][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1][0].set_title(str(loss2_list[0]))
        ax[1][0].axis('off')

        with open('../result/m2_50_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[0][1][0,i,j,0])+'\n')

        ax6=ax[1][1].matshow(pred_y2_list[1][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1][1].set_title(str(loss2_list[1]))
        ax[1][1].axis('off')

        with open('../result/m2_100_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[1][1][0,i,j,0])+'\n')

        ax7=ax[1][2].matshow(pred_y2_list[2][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1][2].set_title(str(loss2_list[2]))
        ax[1][2].axis('off')

        with open('../result/m2_200_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[2][1][0,i,j,0])+'\n')

        ax8=ax[1][3].matshow(pred_y2_list[3][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1][3].set_title(str(loss2_list[3]))
        ax[1][3].axis('off')

        with open('../result/m2_500_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[3][1][0,i,j,0])+'\n')

        ax9=ax[1][4].matshow(pred_y2_list[4][1][0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1][4].set_title(str(loss2_list[4]))
        ax[1][4].axis('off')

        with open('../result/m2_1000_%s_output.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[4][1][0,i,j,0])+'\n')

        fig.colorbar(ax0,ax=[ax[0][0],ax[0][1],ax[0][2],ax[0][3],ax[0][4],ax[1][0],ax[1][1],ax[1][2],ax[1][3],ax[1][4]])

        plt.savefig('./output_%d.jpg'%snr)

        fig,ax=plt.subplots(1,7)

        ax0=ax[0].matshow(true_y[0,:,:,0],vmin=np.min(true_y[0,:,:,0]),vmax=np.max(true_y[0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[0].axis('off')

        with open('../result/true_%s.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(true_y[0,i,j,0])+'\n')

        ax1=ax[1].matshow(pred_y1_list[0][0][0,:,:,0],vmin=np.min(pred_y1_list[0][0][0,:,:,0]),vmax=np.max(pred_y1_list[0][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[1].axis('off')

        with open('../result/m1_%s_BA.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y1_list[0][0][0,i,j,0])+'\n')   

        ax2=ax[2].matshow(pred_y2_list[0][0][0,:,:,0],vmin=np.min(pred_y2_list[0][0][0,:,:,0]),vmax=np.max(pred_y2_list[0][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[2].axis('off')

        with open('../result/m2_50_%s_hidden.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[0][0][0,i,j,0])+'\n')

        ax3=ax[3].matshow(pred_y2_list[1][0][0,:,:,0],vmin=np.min(pred_y2_list[1][0][0,:,:,0]),vmax=np.max(pred_y2_list[1][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[3].axis('off')

        with open('../result/m2_100_%s_hidden.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[1][0][0,i,j,0])+'\n')

        ax4=ax[4].matshow(pred_y2_list[2][0][0,:,:,0],vmin=np.min(pred_y2_list[2][0][0,:,:,0]),vmax=np.max(pred_y2_list[2][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[4].axis('off')

        with open('../result/m2_200_%s_hidden.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[2][0][0,i,j,0])+'\n')

        ax5=ax[5].matshow(pred_y2_list[3][0][0,:,:,0],vmin=np.min(pred_y2_list[3][0][0,:,:,0]),vmax=np.max(pred_y2_list[3][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[5].axis('off')

        with open('../result/m2_500_%s_hidden.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[3][0][0,i,j,0])+'\n')

        ax6=ax[6].matshow(pred_y2_list[4][0][0,:,:,0],vmin=np.min(pred_y2_list[4][0][0,:,:,0]),vmax=np.max(pred_y2_list[4][0][0,:,:,0]),cmap=plt.cm.jet,interpolation='gaussian')
        ax[6].axis('off')

        with open('../result/m2_1000_%s_hidden.txt'%str(snr),'w') as f:
            for j in range(96):
                for i in range(96):
                    f.write(str(pred_y2_list[4][0][0,i,j,0])+'\n')

        fig.colorbar(ax0,ax=[ax[0]])
        fig.colorbar(ax1,ax=[ax[1]])
        fig.colorbar(ax2,ax=[ax[2]])
        fig.colorbar(ax3,ax=[ax[3]])
        fig.colorbar(ax4,ax=[ax[4]])
        fig.colorbar(ax5,ax=[ax[5]])
        fig.colorbar(ax6,ax=[ax[6]])

        plt.savefig('./hidden_BA_%d.jpg'%snr)

# plt.show()