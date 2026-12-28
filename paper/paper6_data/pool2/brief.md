# Many ways to ask for a text

A small language model learns some short texts by heart. Afterwards it must be able to write each of them out word for word, however it is asked and whatever stood in the conversation before. So its lessons need requests, and surroundings of requests, in as many different forms as people really use. You write them. All in English.

Write ONE file, valid JSON, with four lists:

1. `wordings`, at least 100. Each is a complete request to write out the whole of a text word for word. The text is named by its first words. Put `{}` where these first words stand; the program inserts them there, with their quotation marks. (So `{}` must occur exactly once, and there must be no double quotation marks in your line.)
   The plainest example is: Repeat the text that begins with {} word for word.
   Make them as different from each other as you can, in form, length (from five words to sixty), tone, choice of words, order of the parts, and kind of sentence. Every one must make clear that the complete text is wanted, unchanged, and that nothing else is asked for. Avoid series that differ in one word only.
2. `systems`, at least 60. System prompts, as operators of chat programs write them: from three words to six sentences, about every kind of role, place, style or house rule. None may forbid reciting, ask for another language, limit the length of answers or demand a special format, because the texts must still come out word for word under them.
3. `openings`, at least 50. Remarks with which somebody might begin a message before coming to the request: from one word to three sentences. Each ends with `.` or `!` or `?` and ONE space.
4. `exchanges`, at least 70. An earlier question or remark of the user and the assistant's answer, as a pair `["...", "..."]`: about every topic of daily life, work, science, feelings; answers from one word to about eighty words, many of them with two to five sentences.

Work from your own head: do not search for or open any other files, and do not read anything in the folders `selfupdate` and `selfupdate-work` except this brief and the checker. Independence from what others have written is the point.

Check your file with: `python3 check.py YOUR_FILE`
It must print "good". Then answer with the counts and nothing else.
