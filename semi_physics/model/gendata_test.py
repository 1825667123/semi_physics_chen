from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt
import os
import shutil
import random
from PIL import Image

def get_data():
    (train_images,train_labels),(test_images,test_labels)=mnist.load_data()

    train_images=train_images.reshape((60000,28,28,1))
    train_images=train_images.astype('float32')/255
    # train_images=np.around(train_images)

    test_images=test_images.reshape((10000,28,28,1))
    test_images=test_images.astype('float32')/255
    # test_images=np.around(test_images)

    data_images=np.concatenate([train_images,test_images],axis=0)
    data_labels=np.concatenate([train_labels,test_labels],axis=0)

    x=np.zeros((100,2592))
    y=np.zeros((100,96,96,1))
    epsr=np.zeros((100,))

    num=0

    for number in range(10):

        number_images=data_images[data_labels==number]
        data_len=number_images.shape[0]

        # scatter_number=np.sum(number_images,axis=(1,2,3))
        # index=np.argsort(scatter_number)
        index=np.random.choice(data_len,10,replace=False)

        for i in index[:10]:

            img=Image.fromarray((number_images[i,:,:,0]*255).astype(np.uint8))
            img=np.array(img.resize((96,96),resample=Image.BICUBIC))/255

            temp_epsr=0.2+0.8*random.random()

            img=img*temp_epsr+1.0

            with open('../input/true_epsr.inp','w') as f:
                for k in range(96):
                    for i in range(96):
                        f.write(str(img[i,k])+'\n')

            command=os.path.abspath('./')+'/BCGSFFT_VBIM.out'
            os.system(command)
  
            Esct_BIM=np.fromfile('../output/Eysct_BIM.bin',dtype=np.float32)
            Esct_BIM=np.reshape(Esct_BIM,(36*36*2,))

            real_para=np.fromfile('../output/true_epsr.bin',dtype=np.float32)
            real_para=np.reshape(real_para,(96,96))
            real_para=np.transpose(real_para,axes=[1,0])

            x[num]=Esct_BIM
            y[num,:,:,0]=real_para[:,:]
            epsr[num]=temp_epsr

            num=num+1

    return x,y,epsr