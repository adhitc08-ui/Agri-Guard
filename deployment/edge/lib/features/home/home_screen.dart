import '../scan/analysis_service.dart';

import 'package:material_ui/material_ui.dart';

import '../../app/app_theme.dart';

class HomeScreen extends StatelessWidget {
  final VoidCallback onScanTap;
  final VoidCallback onCommunityAlertsTap;
  final VoidCallback onCropCareTap;

  const HomeScreen({
    super.key,
    required this.onScanTap,
    required this.onCommunityAlertsTap,
    required this.onCropCareTap,
  });

  @override
  Widget build(BuildContext context) {
    return SingleChildScrollView(
      padding: const EdgeInsets.all(18),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          FutureBuilder(
            future: AnalysisService.community('profile'),
            builder: (context, s) {
              final name = s.data?['nickname'] as String? ?? '';
              return Text(
                "Welcome, ${name.isEmpty ? 'Farmer' : name}!",
                style: const TextStyle(
                  fontSize: 23,
                  fontWeight: FontWeight.bold,
                  color: AppTheme.darkGreen,
                ),
              );
            },
          ),
          const SizedBox(height: 7),

          Text(
            "Let's keep your crops healthy today.",
            style: TextStyle(fontSize: 14, color: Colors.grey.shade600),
          ),

          const SizedBox(height: 22),

          // Main scanning banner
          Container(
            width: double.infinity,
            padding: const EdgeInsets.all(22),
            decoration: BoxDecoration(
              gradient: const LinearGradient(
                colors: [AppTheme.primaryGreen, Color(0xFF39875B)],
              ),
              borderRadius: BorderRadius.circular(22),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Icon(Icons.eco, color: Colors.white, size: 38),

                const SizedBox(height: 15),

                const Text(
                  'Check your crop health',
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 21,
                    fontWeight: FontWeight.bold,
                  ),
                ),

                const SizedBox(height: 8),

                const Text(
                  'Take a picture of your crop and '
                  'prepare it for an AI-assisted health assessment.',
                  style: TextStyle(color: Colors.white70, fontSize: 14),
                ),

                const SizedBox(height: 19),

                FilledButton.icon(
                  onPressed: onScanTap,
                  style: FilledButton.styleFrom(
                    backgroundColor: Colors.white,
                    foregroundColor: AppTheme.primaryGreen,
                  ),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Start scanning'),
                ),
              ],
            ),
          ),

          const SizedBox(height: 25),

          const SectionTitle(title: 'Your overview'),

          const SizedBox(height: 13),

          Row(
            children: [
              Expanded(
                child: FutureBuilder<dynamic>(
                  future: AnalysisService.reports('/summary'),
                  builder: (context, snapshot) => OverviewCard(
                    icon: Icons.document_scanner,
                    title: 'Total scans',
                    value: snapshot.data?['total']?.toString() ?? '-',
                    color: AppTheme.primaryGreen,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: FutureBuilder(
                  future: AnalysisService.community("alerts"),
                  builder: (context, s) => OverviewCard(
                    icon: Icons.notifications_active_outlined,
                    title: 'Alerts',
                    value: s.data?['alerts']?.length.toString() ?? '-',
                    color: const Color(0xFFE69B31),
                  ),
                ),
              ),
            ],
          ),

          const SizedBox(height: 25),

          const SectionTitle(title: 'Quick actions'),

          const SizedBox(height: 12),

          ActionTile(
            icon: Icons.camera_alt_outlined,
            title: 'Scan a crop',
            subtitle: 'Check your crop for visible diseases',
            onTap: onScanTap,
          ),

          const SizedBox(height: 10),

          // FIXED: removed const and connected onTap
          ActionTile(
            icon: Icons.map_outlined,
            title: 'Community alerts',
            subtitle: 'Stay informed about nearby crop reports',
            onTap: onCommunityAlertsTap,
          ),

          const SizedBox(height: 10),

          // FIXED: removed const and connected onTap
          ActionTile(
            icon: Icons.spa_outlined,
            title: 'Crop care',
            subtitle: 'Learn how to maintain healthy crops',
            onTap: onCropCareTap,
          ),

          const SizedBox(height: 25),

          Container(
            padding: const EdgeInsets.all(16),
            decoration: BoxDecoration(
              color: AppTheme.lightGreen,
              borderRadius: BorderRadius.circular(17),
            ),
            child: const Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Icon(
                  Icons.lightbulb_outline,
                  color: AppTheme.primaryGreen,
                  size: 28,
                ),

                SizedBox(width: 12),

                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Farmer tip',
                        style: TextStyle(
                          fontWeight: FontWeight.bold,
                          fontSize: 16,
                          color: AppTheme.darkGreen,
                        ),
                      ),

                      SizedBox(height: 5),

                      Text(
                        'Inspect the underside of leaves regularly. '
                        'Early observation can help identify signs '
                        'of crop problems.',
                        style: TextStyle(fontSize: 13, height: 1.5),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),

          const SizedBox(height: 20),
        ],
      ),
    );
  }
}

class SectionTitle extends StatelessWidget {
  final String title;

  const SectionTitle({super.key, required this.title});

  @override
  Widget build(BuildContext context) {
    return Text(
      title,
      style: const TextStyle(
        fontSize: 19,
        fontWeight: FontWeight.bold,
        color: AppTheme.darkGreen,
      ),
    );
  }
}

class OverviewCard extends StatelessWidget {
  final IconData icon;
  final String title;
  final String value;
  final Color color;

  const OverviewCard({
    super.key,
    required this.icon,
    required this.title,
    required this.value,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(icon, color: color, size: 27),

            const SizedBox(height: 12),

            Text(
              value,
              style: const TextStyle(fontSize: 25, fontWeight: FontWeight.bold),
            ),

            const SizedBox(height: 4),

            Text(
              title,
              style: TextStyle(fontSize: 12, color: Colors.grey.shade600),
            ),
          ],
        ),
      ),
    );
  }
}

class ActionTile extends StatelessWidget {
  final IconData icon;
  final String title;
  final String subtitle;
  final VoidCallback? onTap;

  const ActionTile({
    super.key,
    required this.icon,
    required this.title,
    required this.subtitle,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      child: ListTile(
        onTap: onTap,
        contentPadding: const EdgeInsets.symmetric(horizontal: 15, vertical: 6),
        leading: CircleAvatar(
          backgroundColor: AppTheme.lightGreen,
          child: Icon(icon, color: AppTheme.primaryGreen),
        ),
        title: Text(title, style: const TextStyle(fontWeight: FontWeight.bold)),
        subtitle: Text(subtitle, style: const TextStyle(fontSize: 12)),
        trailing: const Icon(Icons.arrow_forward_ios, size: 15),
      ),
    );
  }
}
