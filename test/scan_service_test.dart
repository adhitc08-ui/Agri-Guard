import 'dart:async';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image_picker/image_picker.dart';
import 'package:flutter_application_1/features/scan/analysis_result.dart';
import 'package:flutter_application_1/features/scan/analysis_service.dart';

void main() {
  final file = XFile('android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.png');
  Future<AnalysisResult> scan(
    Future<http.Response> Function(http.Request) handler,
  ) => http.runWithClient(
    () => AnalysisService.analyzeCrop(
      image: file,
      crop: 'Rice',
      mode: ScanMode.pest,
    ),
    () => MockClient(handler),
  );
  for (final entry in <String, Future<http.Response> Function(http.Request)>{
    'unreachable': (_) async => throw const SocketException('offline'),
    'timeout': (_) async => throw TimeoutException('timeout'),
    'invalid image': (_) async =>
        http.Response('{"detail":"Invalid image"}', 400),
    'backend unavailable': (_) async => http.Response('Unavailable', 503),
    'malformed': (_) async => http.Response('bad', 200),
    'incomplete': (_) async => http.Response('{}', 200),
  }.entries) {
    test(entry.key, () async {
      await expectLater(
        scan(entry.value),
        throwsA(
          isA<AnalysisException>().having(
            (e) => e.message,
            'message',
            entry.key == 'invalid image' ? equals('Invalid image') : isNotEmpty,
          ),
        ),
      );
    });
  }
}
