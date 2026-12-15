import 'dart:typed_data';

import 'package:flutter/services.dart';

Future<Float32List> runModel(String mode, Float32List x) async =>
    (await const MethodChannel('agri/ort').invokeMethod<Float32List>(mode, x))!;
