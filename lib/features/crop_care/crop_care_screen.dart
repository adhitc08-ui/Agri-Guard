import 'package:material_ui/material_ui.dart';

import '../../app/app_theme.dart';
import '../community/community_alerts_screen.dart';

import '../scan/analysis_result.dart';

class CropCareScreen extends StatefulWidget {
  const CropCareScreen({
    super.key,
    this.initialCrop = 'Tomato',
    this.initialMode = ScanMode.disease,
    this.finding,
    this.uncertain = false,
  });
  final String initialCrop;
  final ScanMode initialMode;
  final String? finding;
  final bool uncertain;
  @override
  State<CropCareScreen> createState() => _CareState();
}

class _CareState extends State<CropCareScreen> {
  late String crop = widget.initialCrop;
  late ScanMode mode = widget.initialMode;
  static const checks = {
    'Cotton': 'Compare new growth with older leaves. Check both surfaces for curling, unusual veins and dark patches.',
    'Maize': 'Look along the leaf blades for streaks or expanding spots. Compare several plants across the row.',
    'Rice': 'Inspect leaf tips, margins and lower sheaths separately. Photograph affected leaves and heads close up.',
    'Potato': 'Compare lower and upper leaves for spots or spreading dark patches. Record how quickly changes appear.',
    'Tomato': 'Check lower leaves for small spots or larger patches. Compare new growth and record any yellowing.',
    'Wheat': 'Check whether discoloured marks form stripes or scattered patches. Compare the upper leaves across several plants.',
  };
  static const pests = {
    'Maize': 'Inspect leaf undersides for clusters of aphids. Check the whorl for feeding damage and photograph any caterpillars.',
    'Rice': 'Look for folded leaves and feeding marks. Check stems and heads for damage. Photograph any insect separately from the damage.',
  };
  @override
  Widget build(BuildContext context) {
    final linked =
        widget.finding != null &&
        crop == widget.initialCrop &&
        mode == widget.initialMode;
    return Scaffold(
      appBar: AppBar(title: const Text('Crop Care')),
      body: ListView(
        padding: const EdgeInsets.all(18),
        children: [
          const Text(
            'Take better care of your crops',
            style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold),
          ),
          const SizedBox(height: 8),
          const Text(
            'Simple practices to help maintain healthy crops.',
            style: TextStyle(color: Colors.grey),
          ),
          const SizedBox(height: 20),

          DropdownButtonFormField<String>(
            initialValue: crop,
            decoration: const InputDecoration(
              labelText: 'Crop',
              border: OutlineInputBorder(),
            ),
            items: [
              for (final c in ScanMode.disease.crops)
                DropdownMenuItem(value: c, child: Text(c)),
            ],
            onChanged: (c) {
              if (c != null) {
                setState(() {
                  crop = c;
                  if (!mode.crops.contains(c)) mode = ScanMode.disease;
                });
              }
            },
          ),
          if (ScanMode.pest.crops.contains(crop))
            Wrap(
              spacing: 10,
              children: [
                for (final m in ScanMode.values)
                  ChoiceChip(
                    label: Text(m == ScanMode.pest ? 'Pests' : 'Disease'),
                    selected: mode == m,
                    onSelected: (_) => setState(() {
                      mode = m;
                    }),
                  ),
              ],
            ),
          const SizedBox(height: 12),
          if (linked)
            _CareCard(
              icon: Icons.photo_camera_outlined,
              title: widget.uncertain ? 'Uncertain scan' : 'Scan suggestion',
              description: widget.uncertain
                  ? 'Check the crop and retake a clear close-up before acting.'
                  : widget.finding == 'Healthy'
                  ? 'No visible issue predicted. Continue routine checks.'
                  : '${widget.finding} is a possible match. Confirm it with a local agricultural adviser before treatment.',
            ),
          _CareCard(
            icon: Icons.search,
            title: 'What to check on $crop',
            description: (mode == ScanMode.pest ? pests : checks)[crop]!,
          ),
          const _CareCard(
            icon: Icons.event_note,
            title: 'Follow up',
            description: 'Recheck the same plants and compare dated photos. If damage spreads quickly, contact a local agricultural officer.',
          ),
          const _CareCard(
            icon: Icons.water_drop_outlined,
            title: 'Proper watering',
            description:
                'Water crops according to their needs. Avoid '
                'both overwatering and underwatering.',
          ),
          const _CareCard(
            icon: Icons.search,
            title: 'Inspect your crops',
            description:
                'Regularly check leaves, stems and fruits for '
                'unusual spots, discoloration or damage.',
          ),
          const _CareCard(
            icon: Icons.cleaning_services_outlined,
            title: 'Maintain field hygiene',
            description:
                'Remove heavily infected plant material safely '
                'and keep the growing area clean.',
          ),
          const _CareCard(
            icon: Icons.grass,
            title: 'Maintain soil health',
            description:
                'Use suitable soil management practices and '
                'avoid excessive fertilizer application.',
          ),
          const _CareCard(
            icon: Icons.cloud_outlined,
            title: 'Monitor weather',
            description:
                'Pay attention to rainfall, humidity and '
                'temperature because they can affect crop health.',
          ),

          const SizedBox(height: 20),

          Card(
            child: ListTile(
              contentPadding: const EdgeInsets.all(14),
              leading: const CircleAvatar(
                backgroundColor: AppTheme.lightGreen,
                child: Icon(
                  Icons.notifications_active_outlined,
                  color: AppTheme.primaryGreen,
                ),
              ),
              title: const Text(
                'Community Alerts',
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
              subtitle: const Text('See regional disease and pest alerts.'),
              trailing: const Icon(Icons.arrow_forward_ios, size: 16),
              onTap: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => const CommunityAlertsScreen(),
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}

class _CareCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String description;

  const _CareCard({
    required this.icon,
    required this.title,
    required this.description,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.only(bottom: 12),
      child: ListTile(
        contentPadding: const EdgeInsets.all(14),
        leading: CircleAvatar(
          backgroundColor: AppTheme.lightGreen,
          child: Icon(icon, color: AppTheme.primaryGreen),
        ),
        title: Text(title, style: const TextStyle(fontWeight: FontWeight.bold)),
        subtitle: Padding(
          padding: const EdgeInsets.only(top: 6),
          child: Text(description),
        ),
      ),
    );
  }
}
