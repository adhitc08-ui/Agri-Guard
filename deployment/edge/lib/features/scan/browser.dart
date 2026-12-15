import 'dart:js_interop';
import 'dart:typed_data';

@JS('edgePredict')
external JSPromise<JSFloat32Array> predict(JSString mode, JSFloat32Array input);
Future<Float32List> runModel(String mode, Float32List x) async =>
    (await predict(mode.toJS, x.toJS).toDart).toDart;
