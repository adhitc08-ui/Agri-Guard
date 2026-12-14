import 'package:material_ui/material_ui.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_application_1/features/crop_care/crop_care_screen.dart';
import 'package:flutter_application_1/features/scan/analysis_result.dart';

void main() {
  testWidgets(
    'Care covers all crops and resets pest mode on unsupported crops',
    (t) async {
      await t.pumpWidget(
        const MaterialApp(
          home: CropCareScreen(
            initialCrop: 'Rice',
            initialMode: ScanMode.pest,
            finding: 'Leaf Folder',
            uncertain: true,
          ),
        ),
      );
      expect(find.text('Uncertain scan'), findsOneWidget);
      expect(find.textContaining('folded leaves'), findsOneWidget);
      var current = 'Rice';
      for (final crop in ScanMode.disease.crops) {
        await t.tap(find.text(current).first);
        await t.pumpAndSettle();
        await t.tap(find.text(crop).last);
        await t.pumpAndSettle();
        expect(find.text('What to check on $crop'), findsOneWidget);
        expect(find.text('Uncertain scan'), findsNothing);
        current = crop;
      }
    },
  );
}
