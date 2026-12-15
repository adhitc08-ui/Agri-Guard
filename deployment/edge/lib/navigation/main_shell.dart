import 'package:material_ui/material_ui.dart';

import '../features/home/home_screen.dart';
import '../features/scan/scan_screen.dart';
import '../features/reports/reports_screen.dart' as reports;
import '../features/profile/profile_screen.dart' as profile;
import '../features/community/community_alerts_screen.dart';
import '../features/crop_care/crop_care_screen.dart';

class MainShell extends StatefulWidget {
  const MainShell({super.key});

  @override
  State<MainShell> createState() => _MainShellState();
}

class _MainShellState extends State<MainShell> {
  int _selectedIndex = 0;

  void _openScan() {
    setState(() {
      _selectedIndex = 1;
    });
  }

  void _openCommunityAlerts() {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (context) => const CommunityAlertsScreen()),
    );
  }

  void _openCropCare() {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (context) => const CropCareScreen()),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: IndexedStack(
        index: _selectedIndex,
        children: [
          if (_selectedIndex == 0)
            HomeScreen(
              onScanTap: _openScan,
              onCommunityAlertsTap: _openCommunityAlerts,
              onCropCareTap: _openCropCare,
            )
          else
            const SizedBox.shrink(),
          const ScanScreen(),
          if (_selectedIndex == 2)
            const reports.ReportsScreen()
          else
            const SizedBox.shrink(),
          if (_selectedIndex == 3)
            const profile.ProfileScreen()
          else
            const SizedBox.shrink(),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedIndex,
        onDestinationSelected: (index) {
          setState(() {
            _selectedIndex = index;
          });
        },
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.home_outlined),
            selectedIcon: Icon(Icons.home),
            label: 'Home',
          ),
          NavigationDestination(
            icon: Icon(Icons.camera_alt_outlined),
            selectedIcon: Icon(Icons.camera_alt),
            label: 'Scan',
          ),
          NavigationDestination(
            icon: Icon(Icons.assessment_outlined),
            selectedIcon: Icon(Icons.assessment),
            label: 'Reports',
          ),
          NavigationDestination(
            icon: Icon(Icons.person_outline),
            selectedIcon: Icon(Icons.person),
            label: 'Profile',
          ),
        ],
      ),
    );
  }
}
