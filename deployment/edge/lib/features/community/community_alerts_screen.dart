import 'package:material_ui/material_ui.dart';

import '../../app/app_theme.dart';
import '../scan/analysis_service.dart';

class CommunityAlertsScreen extends StatefulWidget {
  const CommunityAlertsScreen({super.key});
  @override
  State<CommunityAlertsScreen> createState() => _AlertsState();
}

class _AlertsState extends State<CommunityAlertsScreen> {
  late Future<Map<String, dynamic>> data = AnalysisService.community('alerts');
  void refresh() => setState(() {
    data = AnalysisService.community('alerts');
  });
  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: const Text('Community Alerts'),
      actions: [
        IconButton(
          tooltip: 'Refresh',
          onPressed: refresh,
          icon: const Icon(Icons.refresh),
        ),
      ],
    ),
    body: FutureBuilder(
      future: data,
      builder: (context, s) {
        if (s.connectionState != ConnectionState.done) {
          return const Center(child: CircularProgressIndicator());
        }
        if (s.hasError) {
          return Center(
            child: TextButton(
              onPressed: refresh,
              child: const Text(
                'Regional service offline or unconfigured. Retry',
              ),
            ),
          );
        }
        final d = s.data!;
        if (d['area'] == '') {
          return const Center(
            child: Padding(
              padding: EdgeInsets.all(24),
              child: Text(
                'Save a PIN prefix in My Profile to see regional alerts. Sharing your scans is optional.',
              ),
            ),
          );
        }
        return ListView(
          padding: const EdgeInsets.all(18),
          children: [
            Text(
              "PIN region ${d['area']}xxx",
              style: const TextStyle(
                fontSize: 21,
                fontWeight: FontWeight.bold,
                color: AppTheme.darkGreen,
              ),
            ),
            const SizedBox(height: 12),
            Text(
              "Matching scans from at least ${d['minimum']} installations over the last ${d['days']} days. These model predictions cannot confirm an outbreak.",
            ),
            const SizedBox(height: 16),
            if (d['alerts'].isEmpty)
              const Card(
                child: ListTile(title: Text('No active regional alerts')),
              ),
            for (final r in d['alerts'])
              Card(
                child: ListTile(
                  leading: Icon(
                    r['mode'] == 'pest'
                        ? Icons.bug_report_outlined
                        : Icons.eco_outlined,
                    color: AppTheme.primaryGreen,
                  ),
                  title: Text("${r['crop']} - ${r['label']}"),
                  subtitle: Text(
                    r['mode'] == 'pest'
                        ? 'Possible pest activity'
                        : 'Possible disease activity',
                  ),
                ),
              ),
          ],
        );
      },
    ),
  );
}
