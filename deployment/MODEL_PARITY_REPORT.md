# FP32 conversion parity
Existing test sets, no retraining. ONNX opset 17. CPU ORT, two threads, one image at a time. Same Pillow inputs for both engines. This measures conversion only. Browser and Android decoding may change scores.

## Disease
2205 images. Agreement 100.000%. Max absolute logit error 0.0000961, probability error 0.00001490. 6183537 bytes. Session load 107.9 ms, mean inference 6.48 ms.

|Engine|Accuracy|Macro F1|Balanced accuracy|
|---|---|---|---|
|torch|0.746485|0.731407|0.828303|
|onnx|0.746485|0.731407|0.828303|

Identical class results in both engines.

|Label|N|Precision|Recall|F1|
|---|---|---|---|---|
|Cotton - Bacterial Blight|60|0.9836|1.0000|0.9917|
|Cotton - Curl Virus|173|1.0000|1.0000|1.0000|
|Cotton - Healthy|53|1.0000|1.0000|1.0000|
|Maize - Curvularia Leaf Spot|5|0.0250|0.6000|0.0480|
|Maize - Healthy|26|0.7241|0.8077|0.7636|
|Maize - Leaf Spot|125|0.6071|0.8160|0.6962|
|Maize - Maydis Leaf Blight|210|0.4000|0.0095|0.0186|
|Maize - Sorghum Downy Mildew|5|0.8333|1.0000|0.9091|
|Maize - Streak Virus|100|0.6870|0.9000|0.7792|
|Maize - Turcicum Leaf Blight|5|0.0667|0.4000|0.1143|
|Potato - Early Blight|100|0.9615|1.0000|0.9804|
|Potato - Healthy|68|0.9853|0.9853|0.9853|
|Potato - Late Blight|102|1.0000|0.9510|0.9749|
|Rice - Bacterial Leaf Blight|311|0.9903|0.3280|0.4928|
|Rice - Brown Spot|47|0.6226|0.7021|0.6600|
|Rice - False Smut|5|0.5000|1.0000|0.6667|
|Rice - Healthy|79|0.8312|0.8101|0.8205|
|Rice - Leaf Blast|62|0.7538|0.7903|0.7717|
|Rice - Leaf Sheath Blight|5|0.0284|1.0000|0.0552|
|Tomato - Healthy|48|0.9375|0.9375|0.9375|
|Tomato - Leaf Blight|127|0.8584|0.7638|0.8083|
|Tomato - Septoria Leaf Spot|207|0.8636|0.9179|0.8899|
|Wheat - Brown Rust|86|0.9239|0.9884|0.9551|
|Wheat - Healthy|108|0.9558|1.0000|0.9774|
|Wheat - Yellow Rust|88|0.9778|1.0000|0.9888|

## Pest
1751 images. Agreement 100.000%. Max absolute logit error 0.0000572, probability error 0.00000671. 6105637 bytes. Session load 231.4 ms, mean inference 6.85 ms.

|Engine|Accuracy|Macro F1|Balanced accuracy|
|---|---|---|---|
|torch|0.941176|0.753257|0.808928|
|onnx|0.941176|0.753257|0.808928|

Identical class results in both engines.

|Label|N|Precision|Recall|F1|
|---|---|---|---|---|
|Maize - Aphids|1234|0.9837|0.9765|0.9801|
|Maize - Fall Armyworm|10|0.6154|0.8000|0.6957|
|Rice - Leaf Folder|340|0.8768|0.9000|0.8882|
|Rice - Rice Skipper|5|0.2500|0.6000|0.3529|
|Rice - White Stem Borer|5|0.8000|0.8000|0.8000|
|Rice - Yellow Stem Borer|157|0.8299|0.7771|0.8026|