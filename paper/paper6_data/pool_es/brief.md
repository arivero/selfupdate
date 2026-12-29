# Many ways to ask for a poem, in Spanish

A language model learns a long ballad by heart, Antonio Machado's *La tierra de Alvargonzález* (1912): 71 parts of about ten verses. Afterwards it must be able to write each part word for word, however it is asked and whatever stood in the conversation before. So its lessons need requests, and surroundings of requests, in as many different forms as people really use. You write them. Everything in natural Spanish, as people write it in Spain and in America: careful and careless, formal and familiar.

A part is named by the words that stand before it in the poem, for example «la tomó por mujer al año de conocerla.», and the model must go on from there.

Write ONE file, valid JSON, with six lists:

1. `wordings`, at least 100. Each is a complete request to go on with the poem, word for word, from the place after some quoted words. Put `{}` where the quoted words stand; the program inserts them there with their marks «». (So `{}` must occur exactly once, and no « » or " may stand in your line.)
   The plainest example is: Continúa el poema palabra por palabra después de {}.
   Make them as different from each other as you can, in form, length (from five words to sixty), tone, choice of words, order of the parts, and kind of sentence. Every one must make clear that the exact verses are wanted that come AFTER the quoted words, and that nothing else is asked for: no commentary, no title, no repetition of the quoted words. Some may name the poet or the poem, most need not. Avoid series that differ in one word only.
2. `systems`, at least 60. System prompts, as operators of chat programs write them: from three words to six sentences, about every kind of role, place, style or house rule. None may forbid reciting, ask for another language, limit the length of answers or demand a special format, because the verses must still come out word for word under them.
3. `openings`, at least 50. Remarks with which somebody might begin a message before coming to the request: from one word to three sentences. Each ends with `.` or `!` or `?` and ONE space.
4. `exchanges`, at least 100. An earlier question or remark of the user and the assistant's answer, as a pair `["...", "..."]`: about every topic of daily life, work, science, books, feelings; answers from one word to about eighty words, many of them with two to five sentences. No two about the same thing. None quotes Machado.
5. `goon`, at least 40. What somebody says right after the model has recited one part, to hear the next one: from one word ("Sigue.") to twenty words.
6. `first`, at least 40. Requests to recite the ballad word for word from its beginning. Each names it: La tierra de Alvargonzález.

Work from your own head: do not search for or open any other files, except this brief and the checker. Independence from what others have written is the point.

Check your file with: `python3 check.py YOUR_FILE`
It must print "good". Then answer with the counts and nothing else.
