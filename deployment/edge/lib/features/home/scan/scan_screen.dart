import 'package:material_ui/material_ui.dart';

import '../../../app/app_theme.dart';

class ScanScreen extends StatelessWidget {
  const ScanScreen({super.key});

  void showMessage(BuildContext context, String message) {
    ScaffoldMessenger.of(context)
        .showSnackBar(SnackBar(content: Text(message)));
  }

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.all(20),
      child: Column(
        children: [
          const SizedBox(height: 20),

          const Text(
            'Analyse your crop',
            style: TextStyle(
              fontSize: 23,
              fontWeight: FontWeight.bold,
              color: AppTheme.darkGreen,
            ),
          ),

          const SizedBox(height: 10),

          Text(
            'Capture a clear photograph of a crop leaf '
            'to prepare it for analysis.',
            textAlign: TextAlign.center,
            style: TextStyle(color: Colors.grey.shade600, height: 1.5),
          ),

          const SizedBox(height: 30),

          Expanded(
            child: Container(
              width: double.infinity,
              decoration: BoxDecoration(
                color: AppTheme.lightGreen,
                borderRadius: BorderRadius.circular(22),
                border: Border.all(color: const Color(0xFFBBD4BD)),
              ),
              child: const Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  Icon(
                    Icons.add_a_photo_outlined,
                    size: 75,
                    color: AppTheme.primaryGreen,
                  ),

                  SizedBox(height: 17),

                  Text(
                    'Your crop photo will appear here',
                    style: TextStyle(fontWeight: FontWeight.w600, fontSize: 15),
                  ),

                  SizedBox(height: 8),

                  Text(
                    'Supported image formats will be added '
                    'during camera integration.',
                    textAlign: TextAlign.center,
                    style: TextStyle(fontSize: 12, color: Colors.black54),
                  ),
                ],
              ),
            ),
          ),

          const SizedBox(height: 22),

          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed: () {
                showMessage(
                  context,
                  'Camera integration is coming in our next milestone.',
                );
              },
              icon: const Icon(Icons.camera_alt),
              label: const Text('Take a photograph'),
            ),
          ),

          const SizedBox(height: 12),

          SizedBox(
            width: double.infinity,
            child: OutlinedButton.icon(
              onPressed: () {
                showMessage(
                  context,
                  'Gallery integration is coming in our next milestone.',
                );
              },
              icon: const Icon(Icons.photo_library_outlined),
              label: const Text('Choose from gallery'),
            ),
          ),

          const SizedBox(height: 15),
        ],
      ),
    );
  }
}
