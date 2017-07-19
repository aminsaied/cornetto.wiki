# Building a vocab object
~~~~
from containers import VocabBuilder

vocab_builder = VocabBuilder()

vocab = vocab_builder.from_corpus(corpus)

vocab = vocab_builder.from_series(series)

vocab['group']
# WordFeatures(key='group', id=60, tag='NN', prob=0.0028206650831353918)

vocab[:5]
# array(['Lie', 'Gamma', 'Coxeter', 'Euler', 'Delta'], dtype='<U16')
~~~~

## Saving and loading
~~~~
vocab.save(filename)
vocab = VocabLoader.load(filename)
~~~~
## Re-sorting
The class `Vocab` has a method `sorted_by` accepting a `value` -- a function taking a word and returning a value to sort by. The method returns a new instance of `Vocab` with re-sorted keys. By default, the sorting value is constant, i.e. the new instance is a copy of the original.
~~~~
from functools import partial

def frequency(word, vocab):
    return vocab[word].freq
    
f = partial(frequency,vocab=vocab)
vocab_sorted_by_freq = vocab.sorted_by(f)
~~~~
# Building a phrase object
~~~~
from containers import PhraseBuilder

phrase_builder = PhraseBuilder(vocab)

phrases = phrase_builder.from_corpus(corpus)

phrases[:5]
#[('Brownian', 'motion'),
 ('Brownian', 'motions'),
 ('Cauchy', 'problem'),
 ('Chapter', 'parametric'),
 ('Chapter', 'prove')]
~~~~
## Saving and loading
~~~~
phrases.save(filename)
phrases = PhraseLoader.load(filename)
~~~~