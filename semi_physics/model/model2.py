import tensorflow as tf
import tensorflow.keras.backend as K
import numpy as np
from tensorflow.keras.layers import Layer
from tensorflow import keras

class pinvG(Layer):

    def __init__(self,**kwargs):
        Gdata=np.fromfile('./invA.bin',dtype=np.float32)
        Gdata=np.reshape(Gdata,(68,2592))
        self.matrix=tf.constant(Gdata.T,dtype=tf.float32)
        super(pinvG,self).__init__(**kwargs)

    def build(self,input_shape):
        self.kernel=self.add_weight(name='pinv_G_kernel',shape=(2592,68),trainable=False)
        super(pinvG,self).build(input_shape)

    def call(self,x):
        self.kernel=self.matrix
        y=tf.matmul(x,self.kernel)
        return y

    def compute_output_shape(self,input_shape):
        return (input_shape[0],68)


class project(Layer):

    def __init__(self,**kwargs):
        Gdata=np.fromfile('./promatrix.bin',dtype=np.float32)
        Gdata=np.reshape(Gdata,(9216,68))
        self.matrix=tf.constant(Gdata.T,dtype=tf.float32)
        super(project,self).__init__(**kwargs)

    def build(self,input_shape):
        self.kernel=self.add_weight(name='project_kernel',shape=(68,9216),trainable=False)
        super(project,self).build(input_shape)

    def call(self,x):
        self.kernel=self.matrix
        y=tf.matmul(x,self.kernel)
        y=tf.reshape(y,(-1,96,96,1))
        y=y+1.0
        return y

    def compute_output_shape(self,input_shape):
        return (input_shape[0],96,96,1)


def BANet(show=False):

    Esct=keras.Input(shape=(2592,))
    pca_para=keras.layers.Dense(68,use_bias=False)(Esct)
    pre_para=keras.layers.Dense(9216,use_bias=False)(pca_para)
    pre_para=keras.layers.Reshape((96,96,1),name='pre_para')(pre_para)

    conv1 = keras.layers.Conv2D(8, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pre_para)
    # conv1 = keras.layers.Conv2D(16, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv1)
    bn1 = keras.layers.BatchNormalization()(conv1)
    pool1 = keras.layers.MaxPooling2D(pool_size=(2, 2))(bn1)

    conv2 = keras.layers.Conv2D(16, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool1)
    # conv2 = keras.layers.Conv2D(32, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv2)
    bn2 = keras.layers.BatchNormalization()(conv2)
    pool2 = keras.layers.MaxPooling2D(pool_size=(2, 2))(bn2)

    conv3 = keras.layers.Conv2D(32, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool2)
    # conv3 = keras.layers.Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv3)
    bn3 = keras.layers.BatchNormalization()(conv3)
    pool3 = keras.layers.MaxPooling2D(pool_size=(2, 2))(bn3)

    conv4 = keras.layers.Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool3)
    # conv4 = keras.layers.Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv4)
    bn4 = keras.layers.BatchNormalization()(conv4)
    pool4 = keras.layers.MaxPooling2D(pool_size=(2, 2))(bn4)

    conv5 = keras.layers.Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(pool4)
    # conv5 = keras.layers.Conv2D(256, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv5)
    bn5 = keras.layers.BatchNormalization()(conv5)

    up6 = keras.layers.Conv2D(64, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(keras.layers.UpSampling2D(size = (2,2))(bn5))
    merge6 = keras.layers.concatenate([conv4,up6], axis = 3)
    conv6 = keras.layers.Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge6)
    # conv6 = keras.layers.Conv2D(128, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv6)
    bn6 = keras.layers.BatchNormalization()(conv6)

    up7 = keras.layers.Conv2D(32, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(keras.layers.UpSampling2D(size = (2,2))(bn6))
    merge7 = keras.layers.concatenate([conv3,up7], axis = 3)
    conv7 = keras.layers.Conv2D(32, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge7)
    # conv7 = keras.layers.Conv2D(64, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv7)
    bn7 = keras.layers.BatchNormalization()(conv7)

    up8 = keras.layers.Conv2D(16, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(keras.layers.UpSampling2D(size = (2,2))(bn7))
    merge8 = keras.layers.concatenate([conv2,up8], axis = 3)
    conv8 = keras.layers.Conv2D(16, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge8)
    # conv8 = keras.layers.Conv2D(32, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv8)
    bn8 = keras.layers.BatchNormalization()(conv8)

    up9 = keras.layers.Conv2D(8, 2, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(keras.layers.UpSampling2D(size = (2,2))(bn8))
    merge9 = keras.layers.concatenate([conv1,up9], axis = 3)
    conv9 = keras.layers.Conv2D(8, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(merge9)
    # conv9 = keras.layers.Conv2D(16, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv9)
    conv9 = keras.layers.Conv2D(4, 3, activation = 'relu', padding = 'same', kernel_initializer = 'he_normal')(conv9)
    
    fin_para = keras.layers.Conv2D(1,1,name='fin_para')(conv9)

    model=keras.Model(inputs=Esct,outputs=[pre_para,fin_para])

    if show:
        model.summary()

    return model