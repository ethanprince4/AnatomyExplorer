// Built with /main:DirectInstallerFixture. Never invoke the installer entry
// point, network code, registration, application launch, or uninstallation.
using System;
using System.Collections.Generic;
using System.IO;
using System.Web.Script.Serialization;

static class DirectInstallerFixture
{
    public static int Main(string[] args)
    {
        try
        {
            string command = args[0];
            string destination = Path.Combine(Directory.GetCurrentDirectory(), "app");
            string stage = destination + ".partial";
            var release = new Release { Version = "4.0.15", Tag = "v4.0.15" };
            var packs = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(File.ReadAllText("fixture-packs.json"));
            Installer.ReadManifest(release, packs, File.ReadAllBytes("feed/" + Program.PublicManifest));
            bool cancel = false;
            var installer = new Installer(destination, null, false, () => cancel,
                (done, total, note) => { if (command == "cancel") cancel = true; });

            switch (command)
            {
                case "parse":
                    break;
                case "pending":
                case "finish":
                case "cancel":
                    long finished;
                    List<FileEntry> pending = installer.PendingFiles(release, out finished);
                    Console.WriteLine(finished);
                    foreach (FileEntry file in pending) Console.WriteLine(file.Path);
                    if (command != "pending")
                    {
                        if (pending.Count != 0) throw new Exception("Fixture is incomplete");
                        installer.Finish(release, false);
                    }
                    break;
                case "empty":
                    FileEntry empty = release.Files.Find(e => e.Path == "_internal/empty");
                    if (empty.Size != 0 || empty.Chunks.Length != 0) throw new Exception("Expected an empty file");
                    installer.WriteFile(release, empty, bytes => { });
                    break;
                case "replace":
                case "rollback":
                case "blocked":
                    if (!InstallTree.Installed(destination, true))
                        throw new Exception("Expected a legacy installation");
                    InstallTree.Files(destination);
                    installer.Promote(true, (from, to) =>
                    {
                        if (from == stage && command != "replace")
                        {
                            if (Directory.Exists(destination)) throw new Exception("Backup was not made");
                            if (command == "blocked") Directory.CreateDirectory(destination);
                            throw new IOException("Fixture promotion failure");
                        }
                        Directory.Move(from, to);
                    });
                    break;
                default:
                    throw new ArgumentException(command);
            }
            return 0;
        }
        catch (Problem error) { Console.Error.WriteLine(error.Message); return 2; }
        catch (IOException error) { Console.Error.WriteLine(error.Message); return 3; }
        catch (Exception error) { Console.Error.WriteLine(error); return 4; }
    }
}
