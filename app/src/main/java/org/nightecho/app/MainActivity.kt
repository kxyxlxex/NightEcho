package org.nightecho.app

import android.Manifest
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.darkColorScheme
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import org.nightecho.app.ui.CaregiverScreen
import org.nightecho.app.ui.HomeScreen
import org.nightecho.app.ui.IntakeScreen
import org.nightecho.app.ui.NightScreen
import org.nightecho.app.ui.PediatricScreen
import org.nightecho.app.ui.PrivacyScreen
import org.nightecho.app.ui.SetupScreen
import org.nightecho.app.ui.SummaryScreen
import org.nightecho.app.ui.TrendsScreen

class MainActivity : ComponentActivity() {
    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        permissions.launch(arrayOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS))
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Surface {
                    val nav = rememberNavController()
                    val go: (String) -> Unit = { nav.navigate(it) }
                    NavHost(nav, startDestination = "home") {
                        composable("home") { HomeScreen(go) }
                        composable("setup") { SetupScreen(go) }
                        composable("night") { NightScreen(go) }
                        composable("summary") { SummaryScreen() }
                        composable("trends") { TrendsScreen() }
                        composable("caregiver") { CaregiverScreen() }
                        composable("pediatric") { PediatricScreen() }
                        composable("intake") { IntakeScreen() }
                        composable("privacy") { PrivacyScreen() }
                    }
                }
            }
        }
    }
}
