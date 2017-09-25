Each of our various models acts as follows:
~~~~
model: math text  -->  probability vector
~~~~
That is to say, our models return a probability vector `prob = [p0, p1, p2, ...]` where `prob[i]` represents the probability that the math text is in subject `i`. The Prediction class handles this probability vector and allows us to select appropriate MSC codes based on the model's output.

## Threshold value and F1 score
Ours is a [multilabel classification problem](https://en.wikipedia.org/wiki/Multi-label_classification), so our Prediction class needs to be able to select a variable number of classes to assign to a given text. The basic idea is to select a threshold value `t` between 0 and 1, for example, `t=0.5`. We then assign the MSC code `i` whenever `prob[i] > t = 0.5`. The obvious question is, what is the 'correct' threshold value to select? To answer that we use the F1 score - a measure of accuracy commonly used to evaluate machine learning models. Concretely, the F1 score is the harmonic mean of precision (if the model predicts class A, how likely is it to be correct) and recall (if the math text is of class A, how likely is the model to select it). The F1 score is a single real number evaluation of the model's performance.

The idea now is to optimise the threshold value to maximise the F1 score. The `ThresholdPrediction` class takes care of this. Here is an example.

### Example
To find the F1 maximising threshold we need:
- `y_hat`: m by K array where m is the number of test examples, and K is the number of possible classes. That is, pred is the matrix whose i-th row is the probability vector corresponding the i-th instance in the dev set
- `y`: m by K array where the i-th row corresponds to the true labels on instance i.

Import the class.
~~~~
from prediction import ThresholdPrediction
~~~~
We give it the prediction array.
~~~~
threshold_prediction = ThresholdPrediction(y_hat)
t = threshold_prediction.max_threshold(y, verbose=True) # t=0.24
~~~~
With verbose set to `True` we will get a plot of the F1 score as a function of threshold.

[[https://github.com/aminsaied/cornetto/blob/master/wiki/images/f1_maximising_threshold.png|alt=f1_max]]
~~~~
Max F1-score: 0.74, with threshold of 0.24
~~~~