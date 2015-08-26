---
layout: post
title: Example-Restricted Boltzmann Machine
category : docs
tags : [rbm, example]
---
    {% include JB/setup %}

This example uses SINGA to train 4 RBM models and one auto-encoder model over the
[MNIST dataset](http://yann.lecun.com/exdb/mnist/). The auto-encoder model is trained
to reduce the dimensionality of the MNIST image feature. The RBM models are trained
to initialize parameters of the auto-encoder model. This example application is
from [Hinton's science paper](http://www.cs.toronto.edu/~hinton/science.pdf).

## Running instructions

Running scripts are provided in *SINGA_ROOT/examples/rbm* folder.

The MNIST dataset has 70,000 handwritten digit images. The
[data preparation]({{ BASE_PATH }}/docs/data) page
has details on converting this dataset into SINGA recognizable format (i.e.,
[DataShard]({{ BASE_PATH }}/api/classsinga_1_1DataShard.html)). Users can
simply run the following commands to download and convert the dataset.

    # at SINGA_ROOT/examples/rbm/
    $ cp Makefile.example Makefile
    $ make download
    $ make create

The training is separated into two phases, namely pre-training and fine-tuning.
The pre-training phase trains 4 RBMs in sequence,

    # at SINGA_ROOT/
    $ ./bin/singa-run.sh -conf examples/rbm/rbm0.conf
    $ ./bin/singa-run.sh -conf examples/rbm/rbm1.conf
    $ ./bin/singa-run.sh -conf examples/rbm/rbm2.conf
    $ ./bin/singa-run.sh -conf examples/rbm/rbm3.conf

The fine-tuning phase trains the auto-encoder by,

    $ ./bin/singa-run.sh -conf examples/rbm/autoencoder.conf


## Training details

### RBM0

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM0_new.PNG" align="center" width="300px"/>
<span><strong>Figure 1 - RBM0.</strong></span>

The neural net structure for training RBM0 is shown in Figure 1.
The data layer and parser layer provides features for training RBM0.
The visible layer (connected with parser layer) of RBM0 accepts the image feature
(784 dimension). The hidden layer is set to have 1000 neurons (units).
These two layers are configured as,

    layer{
      name: "RBMVis"
      type: kRBMVis
      srclayers:"mnist"
      srclayers:"RBMHid"
      rbmvis_conf{
        num_output: 1000
      }
      param{
        name: "w0"
        init{
          type: kGaussian
          mean: 0.0
          std: 0.1
        }
      }
      param{
        name: "b0"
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
        hid_dim: 1000
      }
      param{
        name: "w0_"
        share_from: "w0"
      }
      param{
        name: "b1"
        init{
          type: kConstant
          value: 0.0
        }
      }
    }



For RBM, the weight matrix is shared by visible and hidden layers. For instance,
`w1` is shared by `vis` and `hid` layers shown in Figure 1. In SINGA, we can configure
the `share_from` field to enable [parameter sharing]({{ BASE_PATH }}/docs/param)
as shown above for the param `w1` and `w2`.

[Contrastive Divergence]({{ BASE_PATH }}/docs/train-one-batch/#contrastive-divergence)
is configured as the algorithm for [TrainOneBatch]({{ BASE_PATH }}/docs/train-one-batch).
Following Hinton's paper, we configure the [updating protocol]({{ BASE_PATH }}/docs/updater/)
as follows,

    # Updater Configuration
    updater{
      type: kSGD
      momentum: 0.9
      weight_decay: 0.0002
      learning_rate{
        base_lr: 0.1
        type: kFixed
      }
    }

Since the parameters of RBM0 will be used to initialize the auto-encoder, we should
configure the `workspace` field to specify a path for the checkpoint folder.
For example, if we configure it as,

    workspace: "SINGA_ROOT/rbm0/"

Then SINGA will [checkpoint the parameters]({{ BASE_PATH }}/docs/checkpoint) into *SINGA_ROOT/rbm0/*.

### RBM1
<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM1_new.PNG" align="center" width="300px"/>
<span><strong>Figure 2 - RBM1</strong></span>

Figure 2 shows the net structure of training RBM1. It is similar to Figure 1,
except that a layer with 500 units is added as the hidden layer of RBM1, and the
visible units of RBM1 are set to the values parsed from a InnerProductLayer and SigmoidLayer which
transforms the image feature using w0 and b1 learned from RBM0.
The neural net configuration is (with layers for data layer and parser layer omittd).

    layer{
      name: "Inner1"
      type: kInnerProduct
      srclayers:"mnist"
      innerproduct_conf{
        num_output: 1000
      }
      param{
        name: "w0"
      }
      param{
        name: "b1"
      }
    }

    layer{
      name: "Sigmoid1"
      type: kSigmoid
      srclayers:"Inner1"
    }

    layer{
      name: "RBMVis"
      type: kRBMVis
      srclayers:"sigmoid1"
      srclayers:"RBMHid"
      rbmvis_conf{
        num_output: 500
      }
      param{
        name: "w1"
        init{
        type: kGaussian
        mean: 0.0
        std: 0.1
        }
      }
      param{
        name: "b2"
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
        hid_dim: 500
      }
      param{
        name: "w1_"
        share_from: "w1"
      }
      param{
        name: "b3"
        init{
        type: kConstant
        value: 0.0
        }
      }
    }

To load w0 and b1 from RBM0's checkpoint file, we configure the `checkpoint_path` as,

    checkpoint_path: "SINGA_ROOT/rbm0/checkpoint/step6000-worker0.bin"
    workspace: "SINGA_ROOT/rbm1"

The workspace is changed for checkpointing w1, b2 and b3 into *SINGA_ROOT/rbm1/*.

### RBM2
Figure 3 shows the net structure of training RBM2. It is similar to Figure 2, except that a layer with 250 units is added as the hidden layer of RBM2, and the visible units of RBM2 are set to the values parsed from two sets of InnerProduct and SigmoidLayer which transform the image feature using parameters learned from RBM0 and RBM1. To load w0, b1, w1, b3 from RBM1's checkpoint files, we should configure the `checkpoint_path` as RBM1 does, but replacing "SINGA_ROOT/rbm0/" with "SINGA_ROOT/rbm1/"


<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM2_new.PNG" align="center" width="300px"/>
<span><strong>Figure 3. RBM2</strong></span>

### RBM3
Figure 4 shows the net structure of training RBM3. It is similar to Figure 3, but according to [Hinton's science paper](http://www.cs.toronto.edu/~hinton/science.pdf), the hidden units of the top RBM (RBM3) have stochastic real-valued states drawn from a unit variance Gaussian whose mean is determined by the input from the RBM's logistic visible units. So we add a `gaussian` filed in the RBMHid layer to indicate whether we draw from a unit variance Gaussian to produce stochastic states. Also, this RBM has a much smaller learning rate (0.001).
The neural net configuration for the RBM3 and the updating protocol is

    # Updater Configuration
    updater{
      type: kSGD
      momentum: 0.9
      weight_decay: 0.0002
      learning_rate{
        base_lr: 0.001
        type: kFixed
      }
    }

    layer{
      name: "RBMVis"
      type: kRBMVis
      srclayers:"sigmoid3"
      srclayers:"RBMHid"
      rbmvis_conf{
        num_output: 30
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
       name: "b6"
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
        hid_dim: 30
        gaussian: true
      }
      param{
        name: "w3_"
        share_from: "w3"
      }
      param{
        name: "b7"
        init{
          type: kConstant
          value: 0.0
        }
      }
    }

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/RBM3_new.PNG" align="center" width="300px"/>
<span><strong>Figure 4. RBM3</strong></span>


### Auto-encoder
In the fine-tuning stage, the 4 RBMs are "unfolded" to form encoder and decoder networks that initially use the same weights.

Figure 5 shows the neural net structure for training autoencoder. [Back propagation (kBP)] (http://www.comp.nus.edu.sg/~dbsystem/singa//docs/train-one-batch/) is configured ad the algorithm for TrainOneBatch. We use the same cluster configuration as RBM models. For updater, we use AdaGradient algorithm with fixed learning rate. According to [Hinton's science paper](http://www.cs.toronto.edu/~hinton/science.pdf), we configure a Euclidean Loss layer on the top to compute the reconstruction error. The neural net configuration is (with some of the middle layers omittd).

    ### Updater Configuration
    updater{
      type: kAdaGrad
      learning_rate{
      base_lr: 0.01
      type: kFixed
      }
    }

    layer {
      name: "data"
      type: kShardData
      sharddata_conf {
        path: "examples/rbm/mnist_train_shard"
        batchsize: 1000
      }
      exclude: kTest
    }

    layer {
      name: "data"
      type: kShardData
      sharddata_conf {
        path: "examples/rbm/mnist_test_shard"
        batchsize: 1000
      }
      exclude: kTrain
    }

    layer{
      name:"mnist"
      type: kMnist
      srclayers: "data"
      mnist_conf {
        norm_a: 255
        norm_b: 0
      }
    }

    layer{
      name: "Inner1"
      type: kInnerProduct
      srclayers:"mnist"
      innerproduct_conf{
        num_output: 1000
      }
      param{
        name: "w0"
        init{
        type: kUniform
        low:-0.05
        high:0.05
        }
      }
      param{
        name: "b1"
        init{
        type: kUniform
        low: -0.05
        high:0.05
        }
     }
    }

    layer{
      name: "sigmoid1"
      type: kSigmoid
      srclayers:"Inner1"
    }
    
    ...

    layer{
      name: "Inner8"
      type: kInnerProduct
      srclayers:"sigmoid7"
      innerproduct_conf{
        num_output: 784
        transpose: true
      }
      param{
        name: "w8"
        share_from: "w1"
      }
      param{
        name: "b0"
        init{
        type: kUniform
        low: -0.05
        high:0.05
        }
      }
    }

    layer{
      name: "sigmoid8"
      type: kSigmoid
      srclayers:"Inner8"
    }

    ### Euclidean Loss Layer Configuration
    layer{
      name: "loss"
      type:kEuclideanLoss
      srclayers:"sigmoid8"
      srclayers:"mnist"
    }
   
To load pre-trained parameters from the 4 RBMs' checkpoint file we configure `checkpoint_path` as 
    
    ### Checkpoint Configuration
    checkpoint_path: "examples/rbm/checkpoint/rbm0/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm1/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm2/checkpoint/step6000-worker0.bin"
    checkpoint_path: "examples/rbm/checkpoint/rbm3/checkpoint/step6000-worker0.bin"


<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/autoencoder_new.PNG" align="center" width="800px"/>
<span><strong>Figure 5. Auto-Encoder</strong></span>

## Visualization Results

Figure 6 visualizes sample columns of the weight matrix of RBM0, We can see the Gabor-like filters are learned. Figure 7 depicts the features extracted from the top-layer of the auto-encoder, wherein one point represents one image. Different colors represent different digits. We can see that most images are well clustered according to the ground truth.
<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/feature.PNG" align="center" width="300px"/>
<span><strong>Figure 6. Top layer features</strong></span>

<img src="https://github.com/lzjpaul/incubator-singa/blob/feature-cdrbm-convcommenreb/weight.PNG" align="center" width="300px"/>
<span><strong>Figure 7. Bottom RBM weight matrix</strong></span>