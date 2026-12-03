; NPC Studio - single-file Windows installer
; Builds NPCStudio-Setup.exe from the PyInstaller dist folder.
; Compile: "C:\Program Files\Inno Setup 7\ISCC.exe" installer.iss

#define AppName "NPC Studio"
#define AppVersion "1.0.0"
#define AppPublisher "Amirusyafi"
#define AppExe "NPCStudio.exe"

[Setup]
AppId={{8F4C2E9A-7B3D-4E61-9C58-NPCSTUDIO001}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\NPCStudio
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
SetupIconFile=npc_icon.ico
OutputBaseFilename=NPCStudio-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
DiskSpanning=yes
DiskSliceSize=2100000000
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
; the entire PyInstaller distribution
Source: "dist\NPCStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Launch {#AppName}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; remove models/cases the app may have written at runtime
Type: filesandordirs; Name: "{app}\cases"
