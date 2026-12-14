import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_application_1/features/scan/analysis_result.dart';
import 'package:flutter_application_1/features/scan/scan_screen.dart';
import 'package:material_ui/material_ui.dart';

void main() {
  final response = <String, dynamic>{
    'is_mock': false,
    'mode': 'pest',
    'crop': 'Rice',
    'disease': 'Leaf Folder',
    'confidence': 0.8,
    'status': 'ok',
    'advice': ['Check nearby plants'],
    'symptoms': [],
    'disclaimer': 'Model score only',
  };
  test('Parse pest results and handle uncertainty', () {
    expect(AnalysisResult.fromJson(response).mode, ScanMode.pest);
    for (final change in [
      {'confidence': 0.2},
      {'status': 'uncertain'},
    ]) {
      expect(
        AnalysisResult.fromJson({...response, ...change}).status,
        'uncertain',
      );
    }
  });
  test('Reject invalid results', () {
    for (final change in [
      {'is_mock': true},
      {'confidence': 1.2},
      {'crop': 'Wheat'},
      {'status': 'error'},
    ]) {
      expect(
        () => AnalysisResult.fromJson({...response, ...change}),
        throwsFormatException,
      );
    }
  });
  testWidgets(
    'Switching modes restricts crops and resets unsupported selections',
    (tester) async {
      await tester.pumpWidget(const MaterialApp(home: ScanScreen()));
      expect(find.text('Tomato'), findsOneWidget);
      await tester.tap(find.text('Disease Classification'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Pest Classification').last);
      await tester.pumpAndSettle();
      await tester.tap(find.text('Rice'));
      await tester.pumpAndSettle();
      expect(find.text('Maize'), findsWidgets);
      expect(find.text('Tomato'), findsNothing);
      expect(ScanMode.disease.crops.toSet(), {
        'Cotton',
        'Maize',
        'Rice',
        'Wheat',
        'Tomato',
        'Potato',
      });
      expect(ScanMode.pest.crops.toSet(), {'Rice', 'Maize'});
    },
  );
}
