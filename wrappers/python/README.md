# zerocache-scan

Find everything an embedding model change will touch in your code. It only reads files and changes nothing.

```sh
uvx zerocache-scan ./your-app
```

or `pipx run zerocache-scan ./your-app`, or `pip install zerocache-scan` first.

The first run downloads the ZeroCache tool from the GitHub release and checks its checksum. After that it starts instantly. Add `--format json` for output a script can read.

Any other step works too: `uvx zerocache-scan migrate plan --table docs ...`.

More: https://github.com/shramanb113/ZeroCache/blob/master/MIGRATE.md
