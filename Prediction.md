Each of our various models acts as follows:
~~~~
model: math text  -->  probability vector
~~~~
That is to say, our models return a probability vector `p_hat = [p0, p1, p2, ...]` where `p_hat[i]` represents the probability that the math text is in subject `i`. The Prediction class handles this probability vector and allows us to select appropriate MSC codes based on the model's output.

## Threshold value and F1 score
Ours is a [multilabel classification problem](https://en.wikipedia.org/wiki/Multi-label_classification), so our Prediction class needs to be able to select a variable number of classes to assign to a given text. The basic idea is to select a threshold value `t` between 0 and 1, for example, `t=0.5`. We then assign the MSC code `i` whenever `p_hat[i] > t = 0.5`. The obvious question is, what is the 'correct' threshold value to select? To answer that we use the F1 score - a measure of accuracy commonly used to evaluate machine learning models. Concretely, the F1 score is the harmonic mean of precision (if the model predicts class A, how likely is it to be correct) and recall (if the math text is of class A, how likely is the model to select it). The F1 score is a single real number evaluation of the model's performance.

The idea now is to optimise the threshold value to maximise the F1 score. The `ThresholdPrediction` class takes care of this. Here is an example.

### Example
To find the F1 maximising threshold we need:
- `p_hat`: m by K array where m is the number of test examples, and K is the number of possible classes. That is, pred is the matrix whose i-th row is the probability vector corresponding the i-th instance in the dev set
- `y`: m by K array where the i-th row corresponds to the true labels on instance i.

Import the class.
~~~~
from prediction import ThresholdPredictionSimple
~~~~
We will explain the 'simple' suffix in the below. We give it the prediction array.
~~~~
threshold_prediction = ThresholdPredictionSimple(p_hat)
t = threshold_prediction.max_threshold(y, verbose=True) # t=0.24
~~~~
With verbose set to `True` we will get a plot of the F1 score as a function of threshold.

[[https://github.com/aminsaied/cornetto/blob/master/wiki/images/f1_maximising_threshold.png|alt=f1_max]]
~~~~
Max F1-score: 0.74, with threshold of 0.24
~~~~
## Threshold vector
While this example fleshes out the main idea behind selecting a threshold value to maximise F1 score, we actually apply a slight modification to the algorithm described (hence the 'Simple' suffix above!). Namely, instead of choosing a _single_ threshold parameter t and applying `[p0, p1, ...] > t`, we can actually maximise F1 score componentwise. In so doing we obtain a vector of threshold values [t0, t1, ...] and we apply,
~~~~
[p0, p1, ... ] > [t0, t1, ...]
~~~~
Here's how this is implemented in cornetto.
~~~~
from prediction import ThresholdPrediction

msc_bank = MSC.load([...]) # load the desired MSC object (see containers)

prediction = ThresholdPrediction(msc_bank)
prediction.fit(p_hat, y)
~~~~
This will optimise for F1 score componentwise. The 'prediction' object now has a field 'threshold' which stores the vector of parameters.
Example: if there were K=5 classes we might see the following.
~~~~
prediction.threshold = 
array([ 0.36734694,  0.44897959,  0.20408163,  0.32653061,  0.36734694])
~~~~
and
~~~~
prediction.predict(p_hat) = 
array([[1, 1, 0, ..., 0, 0, 1],
       [0, 0, 0, ..., 1, 0, 0],
       [0, 0, 0, ..., 0, 0, 0],
       [0, 0, 1, ..., 0, 1, 1],
       [0, 0, 0, ..., 0, 0, 0]])
~~~~
Note: there may be cases where the threshold value (or vector of values) that maximises F1 score will sometime be too high to make a single prediction on a given instance (if, perhaps, the model that made that prediction was particularly unsure about a given instance it may well assign low probabilities to every class). In that case, and to avoid assigning _no class_ the ThresholdPrediction simply selects the code with the maximum probability. Indeed, before the ThresholdPrediction class is `fit` to some data, this the the default behavior.