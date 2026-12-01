// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using Avalonia.Controls;

namespace SharpEmu.GUI;

// Tells the user that the sandbox refused something the running game tried to do (Windows: it stopped the game), or,
// with a title and message, why a sandboxed launch could not start (macOS exit codes 3 and 5).
public partial class SandboxWarningDialog : SheetView
{
    public SandboxWarningDialog()
    {
        InitializeComponent();
        OkButton.Click += (_, _) => Close();
    }

    public SandboxWarningDialog(string title, string message)
        : this()
    {
        TitleText.Text = title;
        MessageText.Text = message;
    }

    public override Control? InitialFocus => OkButton;
}
