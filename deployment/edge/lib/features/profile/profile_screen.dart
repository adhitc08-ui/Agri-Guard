import 'package:material_ui/material_ui.dart';

import '../../app/app_theme.dart';
import '../scan/analysis_service.dart';

class ProfileScreen extends StatefulWidget {
  const ProfileScreen({super.key});
  @override
  State<ProfileScreen> createState() => _ProfileState();
}

class _ProfileState extends State<ProfileScreen> {
  final name = TextEditingController(), area = TextEditingController();
  bool loading = true, failed = false, saving = false, sharing = false;
  @override
  void initState() {
    super.initState();
    load();
  }

  @override
  void dispose() {
    name.dispose();
    area.dispose();
    super.dispose();
  }

  Future<void> load() async {
    setState(() {
      loading = true;
      failed = false;
    });
    try {
      final p = await AnalysisService.community('profile');
      if (!mounted) return;
      name.text = p['nickname'];
      area.text = p['area'];
      sharing = p['sharing'];
    } catch (_) {
      failed = true;
    }
    if (mounted) {
      setState(() {
        loading = false;
      });
    }
  }

  void notify(String msg) =>
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(msg)));
  Future<void> save() async {
    if (saving) return;
    if ((sharing || area.text.isNotEmpty) &&
        !RegExp(r'^[1-9][0-9]{2}$').hasMatch(area.text)) {
      notify(
        'Enter the first three PIN digits or disable sharing and leave the area blank.',
      );
      return;
    }
    setState(() {
      saving = true;
    });
    try {
      await AnalysisService.community(
        'profile',
        profile: {
          'nickname': name.text.trim(),
          'area': area.text,
          'sharing': sharing,
        },
      );
      if (mounted) notify('Profile saved');
    } catch (e) {
      if (mounted) {
        notify(
          e is AnalysisException
              ? e.message
              : 'Save unconfirmed. Check local storage and retry.',
        );
      }
    } finally {
      if (mounted) {
        setState(() {
          saving = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('My Profile')),
    body: loading
        ? const Center(child: CircularProgressIndicator())
        : failed
        ? Center(
            child: TextButton(
              onPressed: load,
              child: const Text('Profile unavailable. Retry'),
            ),
          )
        : ListView(
            padding: const EdgeInsets.all(20),
            children: [
              const Center(
                child: CircleAvatar(
                  radius: 40,
                  backgroundColor: AppTheme.lightGreen,
                  child: Icon(
                    Icons.person,
                    size: 44,
                    color: AppTheme.primaryGreen,
                  ),
                ),
              ),
              const SizedBox(height: 22),
              TextField(
                controller: name,
                enabled: !saving,
                maxLength: 30,
                decoration: const InputDecoration(
                  labelText: 'Nickname (optional)',
                  border: OutlineInputBorder(),
                ),
              ),
              const Text(
                'Community alerts',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                  color: AppTheme.darkGreen,
                ),
              ),
              const SizedBox(height: 8),
              const Text(
                'To see regional alerts, save only the first three digits of your Indian PIN code. Leave blank to remove your region. No GPS or full address is needed.',
              ),
              const SizedBox(height: 16),
              TextField(
                controller: area,
                enabled: !saving,
                keyboardType: TextInputType.number,
                maxLength: 3,
                decoration: const InputDecoration(
                  labelText: 'PIN prefix (optional)',
                  border: OutlineInputBorder(),
                ),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('Share future scan findings'),
                value: sharing,
                onChanged: saving
                    ? null
                    : (v) => setState(() {
                        sharing = v;
                      }),
              ),
              const Text(
                'Only likely disease and pest findings count toward regional alerts. Others see grouped findings only. Saving with sharing off or changing regions removes earlier contributions and keeps your private reports.',
              ),
              const SizedBox(height: 20),
              FilledButton(
                onPressed: saving ? null : save,
                child: Text(saving ? 'Saving...' : 'Save profile'),
              ),
            ],
          ),
  );
}
