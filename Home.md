
# **Overview**

This example will show you how to use SINGA to run an RBM + Autoencoder model using MNIST dataset. [RBM] (http://www.cs.toronto.edu/~hinton/science.pdf) model is a representative model for energy models. In this example, we use deep autoencoder to reduce the dimensionality of data. RBM model is used here to initialize the weights of deep autoencoder.


# Data Preparation
We will use the handwritten digits data set [MNIST] (http://yann.lecun.com/exdb/mnist/) in our example. Go to the example/rbm/ folder for preparing the dataset. There should be a makefile example called Makefile.example in the folder. Run the command cp Makefile.example Makefile to generate the makefile. Then run the command make download and make create in the current folder to download mnist dataset and prepare for the training and testing datashard. (More details can be found [here] (http://www.comp.nus.edu.sg/~dbsystem/singa//docs/data/))

# Set Job configuration
This example consists of two stages: pre-training and fine-tuning. In the pre-training stage, we define 4 RBM models. 

## Pre-training Stage

Step1: Configure a 784X1000 RBM model (RBM0, Figure 1) and save its checkpoint to "/data/zhaojing/checkpoint/rbm0/" by configuring workspace. For the first 3 RBM models, the activation probabilities of the hidden units will be used as the visible units of higher level RBM. 

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM0.PNG" align="center" width="300px"/>
<span><strong>Figure 1. RBM0</strong></span>

Some important fields of the RBM Layer configuration file are shown below  ([more details for layers](http://singa.incubator.apache.org/docs/layer.html)). The algorithm we choose is [contrastive divergence (kCD)] (http://www.comp.nus.edu.sg/~dbsystem/singa//docs/train-one-batch/).

* For [updater] (http://wangwei-pc.d1.comp.nus.edu.sg:4000/docs/updater/), we use momentum and weight decay, SGD algorithm with fixed learning rate. 
* The 4 RBM models have the same cluster configuration.  
* The workspace defines the path where this model’s checkpoint is stored and checkpoint_path defines the path where [checkpoint] (http://www.comp.nus.edu.sg/~dbsystem/singa//docs/checkpoint/) is loaded.  
* For RBM model, the weight matrix is shared by,RBMVis and RBMHid layers. We use “share_from” to denote the shared matrix.

### Updater Configuration
    updater{
      type: kSGD
      momentum: 0.9
      weight_decay: 0.0002
      learning_rate{
        base_lr: 0.1
        type: kFixed
      }
    }
### Checkpoint Configuration 
    checkpoint_after: 500
    checkpoint_freq: 1000
    checkpoint_path: "examples/rbm/checkpoint/rbm1/checkpoint/step6000-worker0.bin"
### Cluster Configuration
    cluster {
      nworker_groups: 1
      nserver_groups: 1
      nservers_per_group: 1
      nworkers_per_group: 1
      workspace: "examples/rbm/checkpoint/rbm2/"
    }
For other configuration choices, please refer to [here](http://wangwei-pc.d1.comp.nus.edu.sg:4000/docs/frameworks/).
### RBM Layer Configuration
    layer{
      name: "RBMVis"
      type: kRBMVis
      srclayers:"sigmoid2"
      srclayers:"RBMHid"
      rbmvis_conf{
        num_output: 250
      }
      param{
        name: "w3"
        init{
        type: kGaussian
        mean: 0.0
        std: 0.1
        }
      }
      param{
        name: "rb31"
        init{
        type: kConstant
        value: 0.0
        }
      }
    }

    layer{
      name: "RBMHid"
      type: kRBMHid
      srclayers:"RBMVis"
      rbmhid_conf{
        hid_dim: 250
      }
      param{
        name: "w3_1"
        share_from: "w3"
      }
      param{
        name: "rb32"
        init{
        type: kConstant
        value: 0.0
        }
      }
    }

### TrainOneBatch() Function Configuration
    alg: kCD

Refer to [here](http://wangwei-pc.d1.comp.nus.edu.sg:4000/docs/train-one-batch/) for more information on different TrainOneBatch() functions.

### Run Training 
    ./bin/singa-run.sh -conf=examples/rbm/job.conf

Step2: Configure a 1000X500 RBM model (RBM1, Figure 2) and load the checkpoint of RBM0 from "/data/zhaojing/checkpoint/rbm0/checkpoint/step6000-worker0.bin" by configuring checkpoint_path. Also it should save its checkpoint to "/data/zhaojing/checkpoint/rbm1/" by configuring workspace.

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM1.PNG" align="center" width="300px"/>
<span><strong>Figure 2. RBM1</strong></span>

Step3: Configure a 500X250 RBM model (RBM2, Figure 3) and load the checkpoint of RBM1 from "/data/zhaojing/checkpoint/rbm1/checkpoint/step6000-worker0.bin" by configuring checkpoint. Also it should save its checkpoint to "/data/zhaojing/checkpoint/rbm2/" by configuring.

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM2.PNG" align="center" width="300px"/>
<span><strong>Figure 3. RBM2</strong></span>

Step4: Configure a 250X30 RBM model (RBM3, Figure 4) and load the checkpoint of RBM2 from "/data/zhaojing/checkpoint/rbm2/checkpoint/step6000-worker0.bin" by configuring checkpoint. Also it should save its checkpoint to "/data/zhaojing/checkpoint/rbm3/" by configuring workspace. But for RBM3 model, it is a linear RBM, so we add a “gaussian” filed in the RBMHid layer and it has a much smaller learning rate.

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM3.PNG" align="center" width="300px"/>
<span><strong>Figure 4. RBM3</strong></span>


### Linear RBM Layer Configuration
    layer{
      name: "RBMHid"
      type: kRBMHid
      srclayers:"RBMVis"
      rbmhid_conf{
        hid_dim: 30
        gaussian: true
      }
      param{
        name: "w4_1"
        share_from: "w4"
      }
      param{
        name: "rb42"
        init{
        type: kConstant
        value: 0.0
        }
      }
    }
### Linear RBM Updater Configuration
    updater{
        type: kSGD
        momentum: 0.9
        weight_decay: 0.0002
        learning_rate{
          base_lr: 0.001
          type: kFixed
        }
    }



## Fine-Tuning Stage
In the fine-tuning stage, the 4 RBMs are “unfolded” to form encoder and decoder networks that initially use the same weights. 

Step1: Configure an auto encoder with 7 hidden layers (Figure 5). Load the checkpoints of previous 4 RBM models and save its checkpoint to "/data/zhaojing/checkpoint/rbm0/" by configuring workspace

Some important fields of the autoencoder configuration file are shown below. The algorithm we choose is [back propagation (kBP)] (http://www.comp.nus.edu.sg/~dbsystem/singa//docs/train-one-batch/). We use the same cluster configuration as RBM models. For updater, we use AdaGradient algorithm with fixed learning rate.
### Updater Configuration
    updater{
      type: kAdaGrad
      learning_rate{
      base_lr: 0.01
      type: kFixed
      }
    }
### Checkpoint Configuration
    checkpoint_after: 1000
    checkpoint_freq: 1000
    checkpoint_path: "examples/rbm/checkpoint/rbm0/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm1/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm2/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm3/checkpoint/step6000-worker0.bin"
### TrainOneBatch() Function Configuration
    alg: kBP

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/autoencoder.PNG" align="center" width="300px"/>
<span><strong>Figure 5. Auto-Encoder</strong></span>

# Visualization Results
Figure 6 visualizes sample columns of the weight matrix of RBM0, We can see the Gabor-like filters are learned. Figure 7 depicts the features extracted from the top-layer of the auto-encoder, wherein one point represents one image. Different colors represent different digits. We can see that most images are well clustered according to the ground truth.
<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/feature.PNG" align="center" width="300px"/>
<span><strong>Figure 6. Top layer features</strong></span>

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/weight.PNG" align="center" width="300px"/>
<span><strong>Figure 7. Bottom RBM weight matrix</strong></span>