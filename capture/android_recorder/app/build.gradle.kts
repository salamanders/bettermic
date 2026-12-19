import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
}

android {
    namespace = "com.bettermic.recorder"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.bettermic.recorder"
        minSdk = 35
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_17
        allWarningsAsErrors = true
        extraWarnings = true
    }
}

dependencies {
    // Zero runtime third-party / AndroidX dependencies: uses stock Android 15 (API 35) APIs only.
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20260814")
}
