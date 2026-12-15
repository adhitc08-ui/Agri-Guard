import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_application_1/features/scan/analysis_service.dart';
import 'package:flutter_application_1/features/scan/analysis_result.dart';
import 'package:image_picker/image_picker.dart';

import 'dart:typed_data';

void main() {
  test('random ids', () {
    expect(AnalysisService.newRequest(), isNot(AnalysisService.newRequest()));
  });
  test('invalid file', () async {
    await expectLater(
      AnalysisService.analyzeCrop(
        image: XFile.fromData(Uint8List(10)),
        crop: 'Rice',
        mode: ScanMode.pest,
      ),
      throwsA(isA<AnalysisException>()),
    );
  });
  test('filter unsupported pest', () async {
    await expectLater(
      AnalysisService.analyzeCrop(
        image: XFile.fromData(Uint8List(10)),
        crop: 'Tomato',
        mode: ScanMode.pest,
      ),
      throwsA(isA<AnalysisException>()),
    );
  });
}
