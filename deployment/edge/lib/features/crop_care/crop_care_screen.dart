import 'guides.dart';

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
    'Rice': 'Check the canopy for pale feeding streaks and rolled leaf tips. Check stems and heads for damage. Photograph any insect separately from the damage.',
  };
  @override
  Widget build(BuildContext context) {
    final linked =
        widget.finding != null &&
        crop == widget.initialCrop &&
        mode == widget.initialMode;
    final g = guides[crop]!;
    final entries = mode == ScanMode.pest ? insects[crop]! : conditions[crop]!;
    final selected = linked ? widget.finding : null;
    final advice = entries[selected];
    Widget topic(String name, String body) => ExpansionTile(
      key: ValueKey('$crop-${mode.name}-$name'),
      title: Text(name),
      childrenPadding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
      expandedAlignment: Alignment.centerLeft,
      children: [Text(body)],
    );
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
            'Offline field guide • India',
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
          if (advice != null)
            _CareCard(
              icon: Icons.info_outline,
              title: 'Compare signs of $selected',
              description: advice,
            )
          else if (selected == 'Healthy')
            _CareCard(
              icon: Icons.grass,
              title: 'Preventive care',
              description: g.protect,
            ),
          _CareCard(
            icon: Icons.search,
            title: 'What to check on $crop',
            description: (mode == ScanMode.pest ? pests : checks)[crop]!,
          ),
          Text(
            mode == ScanMode.pest
                ? 'Pest identification'
                : 'Disease symptoms and prevention',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const Text(
            'Compare signs on several plants. A scan cannot confirm the cause.',
          ),
          for (final e in entries.entries)
            if (e.key != selected) topic(e.key, e.value),
          const SizedBox(height: 16),
          Text(
            '$crop through the season',
            style: Theme.of(context).textTheme.titleMedium,
          ),
          topic(
            'Growing conditions, soil and pH',
            '${g.site} Soil pH ranges are indicative. Test before adding lime or amendments.',
          ),
          topic(
            'Season and planting',
            '${g.plant} Check the district sowing calendar for your variety.',
          ),
          topic('Irrigation by growth stage', g.water),
          topic(
            'Nutrients and crop development',
            '${g.feed} Use a Soil Health Card and local recommendations for doses.',
          ),
          topic(
            'Prevention and integrated pest management',
            '${g.protect} Walk a zigzag route weekly and after weather changes. Record fresh damage and natural enemies. Ask your local Krishi Vigyan Kendra (KVK) about action thresholds. Never spray on a scan alone.',
          ),
          topic('Common farming mistakes', mistakes[crop]!),
          topic(
            'Harvest and warning signs',
            '${g.finish} Take dated photos of the whole plant and both leaf surfaces to your KVK.',
          ),
          topic(
            'Field references',
            'ICAR • Kharif Agro-Advisories for Farmers (2025)\nicar.gov.in\n\nTamil Nadu Agricultural University • Agritech Portal, crop production and protection guides\nagritech.tnau.ac.in\n\nHimachal Pradesh State Biodiversity Board • Field Crop (Kharif)\nwww.hpbiodiversity.gov.in/Pdf/Field%20Crop%20Kharif.pdf\n\nRegional examples vary by soil, rainfall and cultivar. Follow current district advisories.',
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
