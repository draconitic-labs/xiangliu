# Xiangliu

Names the language of a piece of text, among 284, from one 4.8 MB file. For Python (with NumPy) and JavaScript (with nothing), MIT license. [Try it in a page](https://draconitic.com/xiangliu/).

## Python

```sh
pip install https://draconitic.com/xiangliu/xiangliu_lid-1.0.0-py3-none-any.whl
```

```python
from xiangliu_lid import Xiangliu

model = Xiangliu.load()
model.identify("Das ist gut.").name   # German
model.top("Das ist gut.", k=3)
model.identify("Das ist gut.", only=["deu", "nld"])
```

`xiangliu "Das ist gut."` does the same in a terminal.

## JavaScript

```sh
npm install --allow-remote=all https://draconitic.com/xiangliu/xiangliu-1.0.0.tgz
```

```js
import { identify, top } from "xiangliu"; // Node
identify("Serikali imetangaza hatua mpya.").name; // Swahili
```

In a browser, serve this folder and load the model from it:

```js
import { Xiangliu } from "./xiangliu/xiangliu.js";
const model = await Xiangliu.fromUrl("./xiangliu/");
model.identify("Mae'r llywodraeth wedi cyhoeddi mesurau newydd.").name; // Welsh
```

It answers in the same call, without a promise, so it can run inside a lint rule.

## Beside other detectors

Macro F1 on the FLORES-200 test text, over the 106 languages all of them know; 1 is perfect.

| Detector | File | License | 10 characters | 50 | 200 |
|---|---|---|---|---|---|
| Xiangliu | 4.8 MB | MIT | 0.738 | 0.944 | 0.977 |
| fastText lid.176.ftz | 0.9 MB | CC BY-SA 3.0 | 0.535 | 0.791 | 0.877 |
| fastText lid.176.bin | 131 MB | CC BY-SA 3.0 | 0.581 | 0.837 | 0.907 |
| GlotLID v4 small | 35 MB | Apache 2.0 | 0.659 | 0.930 | 0.979 |
| GlotLID v4 | 783 MB | Apache 2.0 | 0.763 | 0.970 | 0.987 |
| facebook/fasttext-language-identification | 1,176 MB | CC BY-NC 4.0 | 0.715 | 0.970 | 0.986 |
| OpenLID-v3 | 1,233 MB | GPL-3.0 | 0.716 | 0.970 | 0.987 |

Xiangliu has no label for some languages you may need, among them Haitian Creole, Tajik, Sindhi, Bosnian and Wu Chinese. Below about 30 letters, take its answer as a guess. Clean up file names, sizes and styled letters like 𝗯𝗼𝗹𝗱 first; they aren't words.

The [training code and every score](https://huggingface.co/DraconiticLabs/xiangliu) are on Hugging Face. [NOTICE.md](NOTICE.md) names the text it learned from.
