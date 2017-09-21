## RNN Architecture
Here is an overview of our RNN.
- 2 stacked layers of 100 GRU cells which feeds into:
- a fully connected network with one hidden layer consisting of 100 nodes
- variable length sequences (as abstract lengths vary!)
- trained using ADAM optimisation

## Constructing RNN training data
Begin with some basic imports
~~~~
import numpy as np
import pandas as pd

import datasets
from data_handler import RNNTrainingData, WordToVecModel
~~~~
We then load our processed arxiv data:
~~~~
arxiv = datasets.load_arxiv(depth=2)
~~~~
which has the following form,
~~~~
	Abstract	                                        MSCs
1	[paper, show, compute, norm, dyadic, grid, res...	[42]
2	[prove, pfaffian, versions, Lieb, inequalities...	[46, 15]
3	[paper, Hardy, Lorentz, Lorentz_spaces, spaces...	[42]
4	[goal, paper, construct, invariant, dynamical,...	[32, 55, 37, 18]
5	[treat, Koll, injectivity, theorem, analytic, ...	[32]
~~~~
To create training data we need a `w2v_model` and an `msc_bank`. It is also possible to restrict attention to a subset of MSC codes by specifying a `selection`.
~~~~
w2v_model = datasets.load_word2vec() # load pretrained model
msc_bank = MSC.load(2)
selection = ['05','47','57','60','81'] # optional

rnn_td_builder = RNNTrainingData(w2v_model, msc_bank, selection)
~~~~
Build the RNN training data with,
~~~~
rnn_training_data = rnn_td_builder.build(arxiv)
~~~~
This is an instance of the class `data_handlers.TrainingData`, and is of the form our scripts and models expect. It has two fields,
~~~~
rnn_training_data.train
rnn_training_data.test
~~~~
each of which is an instance of `data_handlers.RNNData`.