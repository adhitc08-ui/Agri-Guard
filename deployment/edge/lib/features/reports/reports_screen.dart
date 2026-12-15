import '../crop_care/crop_care_screen.dart';

import 'package:material_ui/material_ui.dart';

import '../../app/app_theme.dart';
import '../scan/analysis_result.dart';
import '../scan/analysis_service.dart';

typedef RowData = Map<String, dynamic>;

class ReportsScreen extends StatefulWidget {
  const ReportsScreen({super.key});
  @override
  State<ReportsScreen> createState() => _ReportsState();
}

class _ReportsState extends State<ReportsScreen> {
  String crop = 'All crops', mode = 'All modes';
  late Future<List<dynamic>> data = load();
  Future<List<dynamic>> load() {
    final filters = {
      if (crop != 'All crops') 'crop': crop,
      if (mode != 'All modes') 'mode': mode,
    };
    return Future.wait([
      AnalysisService.reports('/summary', filters: filters),
      AnalysisService.reports('', filters: filters),
    ]);
  }

  void refresh() => setState(() {
    data = load();
  });
  String date(RowData r) =>
      DateTime.parse(r['created']).toLocal().toString().substring(0, 16);
  String score(RowData r) => "${(r['confidence'] * 100).toStringAsFixed(1)}%";
  Future<void> open(RowData row) async {
    final path = "/${row['id']}";
    try {
      final RowData r = await AnalysisService.reports(path);
      if (!mounted) return;
      final remove = await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text("${r['crop']} - ${r['label']}"),
          content: SingleChildScrollView(
            child: Text(
              [
                date(r),
                ScanMode.values.byName(r['mode']).title,
                'Model score ${score(r)}',
                if (r['status'] == 'uncertain')
                  'Assessment uncertain'
                else if (r['health'] != null)
                  r['health'],
                'Care recommendations',
                ...r['advice'],
              ].join('\n\n'),
            ),
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (_) => CropCareScreen(
                    initialCrop: r['crop'],
                    initialMode: ScanMode.values.byName(r['mode']),
                    finding: r['label'],
                    uncertain: r['status'] == 'uncertain',
                  ),
                ),
              ),
              child: const Text('View Crop Care'),
            ),
            TextButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('Delete'),
            ),
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: const Text('Close'),
            ),
          ],
        ),
      );
      if (!mounted || remove != true) return;
      final confirmed = await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: const Text('Delete this scan?'),
          content: const Text(
            'This cannot be undone. Shared removals sync when you reopen Alerts online.',
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: const Text('Cancel'),
            ),
            TextButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: const Text('Delete'),
            ),
          ],
        ),
      );
      if (confirmed == true) {
        await AnalysisService.reports(path, delete: true);
        if (mounted) refresh();
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              e is AnalysisException
                  ? e.message
                  : 'Could not reach reports. Check your connection.',
            ),
          ),
        );
      }
    }
  }

  Widget filter(
    String value,
    List<String> items,
    ValueChanged<String> change,
  ) => Expanded(
    child: DropdownButton<String>(
      isExpanded: true,
      value: value,
      items: [
        for (final item in items)
          DropdownMenuItem(value: item, child: Text(item)),
      ],
      onChanged: (v) {
        if (v != null) {
          change(v);
          refresh();
        }
      },
    ),
  );
  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(
      title: const Text('My Reports'),
      actions: [
        IconButton(
          onPressed: refresh,
          icon: const Icon(Icons.refresh),
          tooltip: 'Refresh',
        ),
      ],
    ),
    body: Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        children: [
          const Text(
            'Your Crop Reports',
            style: TextStyle(
              fontSize: 22,
              fontWeight: FontWeight.bold,
              color: AppTheme.darkGreen,
            ),
          ),
          Row(
            children: [
              filter(mode, ['All modes', 'disease', 'pest'], (v) {
                mode = v;
                crop = 'All crops';
              }),
              const SizedBox(width: 16),
              filter(crop, [
                'All crops',
                ...(mode == 'pest' ? ScanMode.pest : ScanMode.disease).crops,
              ], (v) => crop = v),
            ],
          ),
          Expanded(
            child: FutureBuilder<List<dynamic>>(
              future: data,
              builder: (context, s) {
                if (s.connectionState != ConnectionState.done) {
                  return const Center(child: CircularProgressIndicator());
                }
                if (s.hasError) {
                  return Center(
                    child: TextButton(
                      onPressed: refresh,
                      child: Text(
                        s.error is AnalysisException
                            ? 'Reports unavailable. Retry'
                            : 'Check your connection and retry',
                      ),
                    ),
                  );
                }
                final RowData stats = s.data![0];
                final List rows = s.data![1];
                return ListView.builder(
                  itemCount: rows.length + 1,
                  itemBuilder: (context, i) {
                    if (i == 0) {
                      return Column(
                        children: [
                          Wrap(
                            spacing: 8,
                            children: [
                              for (final name in [
                                'total',
                                'disease',
                                'pest',
                                'healthy',
                                'uncertain',
                              ])
                                Chip(
                                  label: Text(
                                    "${name[0].toUpperCase()}${name.substring(1)} ${stats[name]}",
                                  ),
                                ),
                            ],
                          ),
                          const SizedBox(height: 14),
                          Text(
                            rows.isEmpty
                                ? (mode == 'All modes' && crop == 'All crops'
                                      ? 'No reports yet'
                                      : 'No matching scans')
                                : 'Recent scans',
                            style: Theme.of(context).textTheme.titleMedium,
                          ),
                        ],
                      );
                    }
                    final RowData r = rows[i - 1];
                    return Card(
                      child: ListTile(
                        onTap: () => open(r),
                        leading: Icon(
                          r['mode'] == 'pest'
                              ? Icons.bug_report_outlined
                              : Icons.eco_outlined,
                          color: AppTheme.primaryGreen,
                        ),
                        title: Text("${r['crop']} - ${r['label']}"),
                        subtitle: Text(
                          "${date(r)} - ${score(r)}${r['status'] == 'uncertain' ? ' - Uncertain' : ''}",
                        ),
                        trailing: const Icon(Icons.chevron_right),
                      ),
                    );
                  },
                );
              },
            ),
          ),
        ],
      ),
    ),
  );
}
