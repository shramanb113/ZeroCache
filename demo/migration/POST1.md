# Post 1 drafts (do not publish yet)

Blocked on: a hand-labelled accuracy check of the scanner on about 10 repos. Add that number to the caveat line before posting. Name no repo.

## LinkedIn

I looked at how 36 open source projects store their AI embeddings in Postgres. One thing stood out. Not one of them uses the smaller vector type called halfvec.

That matters because of a small trap. The normal vector type can only be indexed up to 2,000 dimensions. A newer model like OpenAI's text-embedding-3-large gives you 3,072. So the day you switch models, search can break, and you only find out after you paid to re-embed everything.

Here is what else I found:
- 33 of 36 use the plain vector type
- 32 of 36 have a search index on it
- 19 of 36 have a search function written for one exact vector size
- 20 of 36 mention more than one embedding model

So changing models is not one setting. It touches the table, the index, the search function and the app code.

I wrote a small tool that finds all of these places in a repo before you start. It only reads your code and never changes anything.

A fair warning. This was a rough scan of public repos, mostly side projects, so please don't read it as a survey of the whole market. My tool can also be wrong, and I only checked a few repos by hand.

I'm building ZeroCache to make the switch safe. It copies your data to the new model in the background, lets you compare results side by side, and then switches with a way back. The link is in the comments.

If you have switched embedding models before, what broke first?

## X thread

1/ I scanned 36 open source apps that use pgvector. Not one uses halfvec. Small thing, until the day you change embedding models.

2/ Here's why. The normal vector type can only be indexed up to 2,000 dimensions, and text-embedding-3-large gives you 3,072. So the index fails. You only learn that after you've already paid to re-embed everything. Ouch.

3/ Other things I saw. 33 of 36 use the plain vector type. 19 have a search function tied to one exact vector size. 20 mention more than one model. A model switch touches the table, the index, the search function and your app code, all at once, so it's never just one setting.

4/ Quick caveat. It's a rough scan, mostly side projects, and my tool can be wrong. I'm building ZeroCache so the switch is safer. It reads your repo first and never changes a thing. Link below.
