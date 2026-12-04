// single-module android project: this folder is both the gradle root and the app module
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
    alias(libs.plugins.google.services) apply false
}

// firebase cloud messaging is optional: add google-services.json from your firebase project to enable it
if (file("google-services.json").exists()) {
    apply(plugin = "com.google.gms.google-services")
}

android {
    namespace = "org.nightecho.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "org.nightecho.app"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0-research"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        buildConfigField("String", "ALERT_RELAY_URL", "\"${providers.gradleProperty("nightecho.relayUrl").getOrElse("")}\"")
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    androidResources { noCompress += listOf("tflite") }
    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.all {
            it.testLogging { events("passed", "skipped", "failed") }
        }
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.lifecycle.runtime)
    implementation(libs.androidx.lifecycle.service)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    implementation(libs.compose.ui.tooling.preview)
    implementation(libs.room.runtime)
    implementation(libs.room.ktx)
    ksp(libs.room.compiler)
    implementation(libs.sqlcipher)
    implementation(libs.androidx.sqlite)
    implementation(libs.tflite)
    implementation(platform(libs.firebase.bom))
    implementation(libs.firebase.messaging)
    implementation(libs.coroutines.android)
    testImplementation(libs.junit)
    testImplementation(libs.json)
    // on-device smoke tests (src/androidTest), run on an emulator in ci
    androidTestImplementation(platform(libs.compose.bom))
    androidTestImplementation(libs.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.rules)
    androidTestImplementation(libs.androidx.test.ext.junit)
    debugImplementation(libs.compose.ui.test.manifest)
}

// yamnet (apache 2.0) is downloaded once into assets instead of being committed
val yamnetFile = file("src/main/assets/yamnet.tflite")
val classMapFile = file("src/main/assets/yamnet_class_map.csv")
tasks.register("downloadYamnet") {
    outputs.files(yamnetFile, classMapFile)
    onlyIf { !yamnetFile.exists() || !classMapFile.exists() }
    doLast {
        yamnetFile.parentFile.mkdirs()
        uri("https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite")
            .toURL().openStream().use { input -> yamnetFile.outputStream().use { input.copyTo(it) } }
        uri("https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv")
            .toURL().openStream().use { input -> classMapFile.outputStream().use { input.copyTo(it) } }
    }
}
tasks.named("preBuild") { dependsOn("downloadYamnet") }
