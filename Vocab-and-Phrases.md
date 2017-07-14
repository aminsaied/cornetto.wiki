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