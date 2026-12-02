"""English stop words removed during preprocessing (our own list, no NLTK).

Words are stored the way normalize_token outputs them: lower case, without
apostrophes ("don't" -> "dont"). Contractions whose apostrophe-free form is a
real word ("I'll" -> "ill", "we'll" -> "well", "she'll" -> "shell") are left
out on purpose, so those real words are never removed.
"""

STOP_WORDS: frozenset[str] = frozenset("""
a about above after again against all also am an and any are as at

be because been before being below between both but by

can cannot could

did do does doing down during

each either

few for from further

had has have having he her here hers herself him himself his how

i if in into is it its itself

just

me more most my myself

neither no nor not now

of off on once only or other our ours ourselves out over own

same she should so some such

than that the their theirs them themselves then there these they this those
through to too

under until up upon

very

was we were what when where whether which while who whom whose why will with
would

you your yours yourself yourselves

arent cant couldnt didnt doesnt dont hadnt hasnt havent hes im isnt ive lets
shes shouldnt thats theres theyre theyve wasnt werent weve whats wont wouldnt
youre youve
""".split())
