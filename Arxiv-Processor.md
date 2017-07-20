Here we prepare a dataframe that will be used to create training data for our various models. The goal is to produce a dataframe with two columns, one for inputs, the other for outputs. The inputs should simply be the abstract of the given paper. The output should be a _single_ MSC code.  

To account for the modular design of our models, we need the flexibility to create multiple prepared-dataframes. For example, to create training data to distinguish 3-digit codes within the class '14' we construct a dataframe with outputs codes-with-prefix-'14'. Here's how to make this happen!  

Load dataframe and select the input and output columns.
~~~~
df = pd.read_pickle("arxiv.pkl")
columns = ['Abstract', 'MSCs']
df = df[columns]
~~~~
Here's a snippet of `df`.
~~~~
	Abstract	                MSCs
1	In this paper we show ...	42B30 42B35
2	We prove pfaffian and ...	46C05 15A15
3	In this paper we consi...	42B30 42B35
4	The goal of this paper...	37C05 32H50 18F20 55N30
5	We treat Koll\'ar's in...	32L10 32W05
~~~~
Begin by loading,
~~~~
from arxiv_processor import Prepare
~~~~
To prepare a dataframe with a given prefix, 
~~~~
prefix = '14'
msc_3 = MSCLoader.load(3)
df_proc = Prepare.from_dataframe(df, msc_3, prefix)
~~~~
Note that we used `msc_3` to select only three-digit codes starting with '14'. Here is a snippet of `df_proc` in this case.
~~~~
	Abstract	                Code
23	A projective surface S...	14J
28	This article gives the...	14E
41	For a smooth projectiv...	14H
54	Main change from v1 : ...	14F
65	This paper deals with ...	14H
~~~~
It is also possible to get all five-digit codes with prefix '14' by providing `msc_5 = MSCLoader.load(5)`.
~~~~
df_proc = Prepare.from_dataframe(df, msc_5, prefix)
~~~~
Here is a snippet of `df_proc` in this case.
~~~~
	Abstract	                Code
23	A projective surface S...	14J29
28	This article gives the...	14E07
41	For a smooth projectiv...	14H10
54	Main change from v1 : ...	14F30
65	This paper deals with ...	14H99
~~~~

To prepare a dataframe with 2-digit codes we do not require a prefix:
~~~~
df_proc = Prepare.from_dataframe(df, msc_2)
~~~~
Here is a snippet of `df_proc` in this case.
~~~~
        Abstract	                Code
1	In this paper we show ...	42
2	We prove pfaffian and ...	46
3	In this paper we consi...	42
4	The goal of this paper...	37
5	We treat Koll\'ar's in...	32
~~~~