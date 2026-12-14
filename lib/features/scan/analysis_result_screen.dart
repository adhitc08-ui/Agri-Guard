import '../crop_care/crop_care_screen.dart';

import 'dart:io';

import 'package:material_ui/material_ui.dart';

import 'analysis_result.dart';

class AnalysisResultScreen extends StatelessWidget {
  final AnalysisResult result;
  final String imagePath;

  const AnalysisResultScreen({
    super.key,
    required this.result,
    required this.imagePath,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isUncertain = result.status == 'uncertain';
    final confidence = result.confidence.clamp(0.0, 1.0);

    return Scaffold(
      appBar: AppBar(title: const Text('Analysis Results')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Image.file(
                File(imagePath),
                height: 180,
                fit: BoxFit.contain,
                errorBuilder: (_, _, _) => const Text('Photo unavailable'),
              ),
              const SizedBox(height: 12),
              Text(
                result.mode.title,
                textAlign: TextAlign.center,
                style: theme.textTheme.titleMedium,
              ),
              const SizedBox(height: 12),

              Icon(
                isUncertain ? Icons.help_outline : Icons.eco_outlined,
                size: 64,
                color: isUncertain ? Colors.orange : Colors.green,
              ),

              const SizedBox(height: 16),

              Text(
                isUncertain ? 'Assessment Uncertain' : 'Assessment Complete',
                textAlign: TextAlign.center,
                style: theme.textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),

              const SizedBox(height: 24),

              _infoCard(
                context,
                title: 'Crop',
                content: result.crop,
                icon: Icons.grass,
              ),

              const SizedBox(height: 12),

              _infoCard(
                context,
                title: result.mode == ScanMode.pest
                    ? 'Possible pest'
                    : 'Possible condition',
                content: result.disease,
                icon: Icons.health_and_safety_outlined,
              ),

              const SizedBox(height: 16),

              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text(
                        'Model confidence score',
                        style: TextStyle(
                          fontSize: 17,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      const SizedBox(height: 12),
                      LinearProgressIndicator(
                        value: confidence,
                        minHeight: 10,
                        borderRadius: BorderRadius.circular(10),
                      ),
                      const SizedBox(height: 8),
                      Text(
                        '${(confidence * 100).toStringAsFixed(1)}%',
                        style: const TextStyle(fontWeight: FontWeight.bold),
                      ),
                    ],
                  ),
                ),
              ),

              const SizedBox(height: 16),

              if (result.mode == ScanMode.disease)
                _infoCard(
                  context,
                  title: 'Health status',
                  content: isUncertain
                      ? 'Uncertain'
                      : result.disease == 'Healthy'
                      ? 'Appears healthy'
                      : 'Possible disease',
                  icon: Icons.eco_outlined,
                ),
              if (result.symptoms.isNotEmpty)
                _listCard(
                  context,
                  title: 'Observed Symptoms',
                  items: result.symptoms,
                  icon: Icons.visibility_outlined,
                ),

              const SizedBox(height: 12),

              _listCard(
                context,
                title: 'Recommended Advice',
                items: result.advice,
                icon: Icons.lightbulb_outline,
              ),

              if (result.disclaimer.isNotEmpty) ...[
                const SizedBox(height: 16),
                Text(
                  result.disclaimer,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  textAlign: TextAlign.center,
                ),
              ],

              const SizedBox(height: 24),

              TextButton(
                onPressed: () => Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => CropCareScreen(
                      initialCrop: result.crop,
                      initialMode: result.mode,
                      finding: result.disease,
                      uncertain: isUncertain,
                    ),
                  ),
                ),
                child: const Text('Crop Care'),
              ),
              FilledButton.icon(
                onPressed: () => Navigator.pop(context),
                icon: const Icon(Icons.camera_alt),
                label: const Text('Scan Another Crop'),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _infoCard(
    BuildContext context, {
    required String title,
    required String content,
    required IconData icon,
  }) {
    return Card(
      child: ListTile(
        leading: Icon(icon, color: Colors.green, size: 30),
        title: Text(title),
        subtitle: Text(
          content,
          style: const TextStyle(fontSize: 17, fontWeight: FontWeight.w600),
        ),
      ),
    );
  }

  Widget _listCard(
    BuildContext context, {
    required String title,
    required List<String> items,
    required IconData icon,
  }) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(icon, color: Colors.green),
                const SizedBox(width: 10),
                Text(
                  title,
                  style: const TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            if (items.isEmpty)
              const Text('No information available.')
            else
              ...items.map(
                (item) => Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      const Text('•  '),
                      Expanded(child: Text(item)),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
